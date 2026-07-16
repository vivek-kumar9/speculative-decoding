"""Speculative decoding for LLM inference acceleration.

An from-scratch implementation of the algorithm in:

* Leviathan, Kalman & Matias (2023), *Fast Inference from Transformers via
  Speculative Decoding*, arXiv:2211.17192 (ICML 2023).
* Chen et al. (2023), *Accelerating Large Language Model Decoding with
  Speculative Sampling*, arXiv:2302.01318.

Notation follows Leviathan: ``p`` is the target, ``q`` is the draft. See
:mod:`specdec.sampling` for why that matters.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .baseline import DecodeConfig, DecodeResult, generate_baseline
from .cache import CacheInvariantError, KVCache
from .device import (
    device_report,
    is_publishable,
    resolve_device,
    resolve_dtype,
    sync,
    warn_if_not_publishable,
)
from .models import ModelPair, PairConfig, TokenizerMismatch, load_config, load_pair
from .sampling import (
    acceptance_prob,
    acceptance_rate,
    apply_sampling_transform,
    residual_probs,
    sample_from_probs,
)
from .seeding import DEFAULT_SEED, derive_seed, make_generator, set_global_seed

__all__ = [
    "DEFAULT_SEED",
    "CacheInvariantError",
    "DecodeConfig",
    "DecodeResult",
    "KVCache",
    "ModelPair",
    "PairConfig",
    "TokenizerMismatch",
    "acceptance_prob",
    "acceptance_rate",
    "apply_sampling_transform",
    "derive_seed",
    "device_report",
    "generate_baseline",
    "is_publishable",
    "load_config",
    "load_pair",
    "make_generator",
    "residual_probs",
    "resolve_device",
    "resolve_dtype",
    "sample_from_probs",
    "set_global_seed",
    "sync",
    "warn_if_not_publishable",
]
