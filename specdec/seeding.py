"""Seed management.

* :func:`set_global_seed` sets the process-wide RNGs, so model init and library
  randomness are reproducible.
* :func:`make_generator` creates a separate ``torch.Generator``. The tests need the
  baseline and speculative decoding to draw from independent streams. With a shared
  global RNG, a change in the number of draws in one would change the samples of the
  other.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

DEFAULT_SEED = 1234


def set_global_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch process-wide.

    ``deterministic`` also asks cuDNN for reproducible kernels. That costs some speed,
    so the benchmark turns it off.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Does nothing when CUDA is absent.
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create an RNG stream on ``device``.

    ``torch.multinomial`` and ``torch.rand`` need the generator on the same device as
    the tensors, so pass the model's device: ``make_generator(seed,
    device=model.device)``.

    CUDA and CPU generators give different streams for the same seed, so results are
    reproducible per device: a Colab run on Colab, a Mac run on the Mac. The default is
    ``"cpu"`` because the CPU test suite relies on it. Code that runs on a GPU passes
    its device, and :func:`specdec.sampling.sample_from_probs` checks that they match.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a stable child seed from a base seed and any labels.

    Gives each (config, prompt, repeat) its own reproducible stream. ``hash()`` wouldn't
    work, because PYTHONHASHSEED randomises string hashing between runs.
    """
    import hashlib

    key = "|".join([str(base_seed), *(str(p) for p in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # 2**31 - 1 is within the range every backend accepts.
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)
