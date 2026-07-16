"""Config loading and the tokenizer-compatibility assertion.

The assertion under test is the one that protects against the worst class of bug
in this project: a draft and target that disagree about the token space. If token
id 4242 means different things to the two models, the acceptance test compares the
probabilities of two different symbols. Nothing crashes. The text stays fluent.
The distribution is simply not the target's.

Model cards claim tokenizer compatibility. This checks it.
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
# Config loading -- no model pair may be hardcoded
# --------------------------------------------------------------------------


def test_load_dev_ratio_config() -> None:
    cfg = load_config("dev-ratio")
    assert cfg.draft_model == "gpt2"
    assert cfg.target_model == "gpt2-large"
    assert cfg.dtype == "fp32"
    assert cfg.device == "cpu", "the test suite must never touch MPS"


def test_load_dev_fast_config() -> None:
    cfg = load_config("dev-fast")
    assert cfg.draft_model == "gpt2"
    assert cfg.target_model == "gpt2-medium"
    assert cfg.device == "cpu"


def test_bench_config_is_cuda_and_fp16() -> None:
    cfg = load_config("bench-t4")
    assert cfg.device == "cuda"
    assert cfg.dtype == "fp16"
    assert "Qwen" in cfg.target_model


def test_all_configs_parse() -> None:
    """Every committed config must load; a broken one should fail here, not on Colab."""
    from specdec.models import CONFIG_DIR

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = load_config(path.stem)
        assert cfg.draft_model and cfg.target_model
        assert cfg.seed == 1234, f"{path.stem}: seed must be pinned"


def test_missing_config_lists_alternatives() -> None:
    with pytest.raises(FileNotFoundError, match="available"):
        load_config("no-such-config")


# --------------------------------------------------------------------------
# The tokenizer assertion
# --------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab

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
    """The hash must depend on the mapping, not on dict insertion order."""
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
    """Same tokens, same size, different ids -- the subtle, dangerous case.

    A size check alone would pass this. It is exactly the failure that silently
    corrupts the acceptance test, so the fingerprint covers the full mapping.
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
    """config.vocab_size > len(tokenizer) is legitimate (padded embeddings).

    Requiring exact equality here would reject real, correct model pairs, so we
    require the two models to agree with each other and to cover the tokenizer.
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
    """Tokens with no logit would index out of the probability vector."""
    vocab = {f"t{i}": i for i in range(100)}
    with pytest.raises(TokenizerMismatch, match="smaller than the tokenizer"):
        assert_tokenizer_compatible(
            _FakeTokenizer(vocab), _FakeTokenizer(dict(vocab)), _FakeModel(50), _FakeModel(50)
        )


# --------------------------------------------------------------------------
# Against the real dev pair
# --------------------------------------------------------------------------


@pytest.mark.needs_model
def test_real_gpt2_pair_shares_a_tokenizer() -> None:
    """gpt2 and gpt2-large really do share a vocabulary -- verified, not assumed."""
    transformers = pytest.importorskip("transformers")
    # Tokenizer files only -- this test does not need gpt2-large's weights.
    draft = transformers.AutoTokenizer.from_pretrained("gpt2")
    target = transformers.AutoTokenizer.from_pretrained("gpt2-large")
    info = assert_tokenizer_compatible(draft, target)
    assert info["tokenizer_vocab_size"] == 50257
