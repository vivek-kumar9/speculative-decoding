"""Seed management.

Two distinct needs, kept separate on purpose:

* :func:`set_global_seed` pins the process-wide RNGs. It makes model init and any
  library-internal randomness reproducible.
* :func:`make_generator` produces an *explicit, independent* ``torch.Generator``.
  The correctness suite needs baseline and speculative decoding to draw from
  independent streams while both remaining reproducible; sharing the global RNG
  would couple them, so that a change in how many draws speculative decoding
  makes would perturb the baseline's samples and vice versa.

Threading an explicit generator through every sampling call is more verbose than
calling ``torch.multinomial`` bare, but it is what makes "same seed, same output"
a property of the code rather than a hope.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

DEFAULT_SEED = 1234


def set_global_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch process-wide.

    ``deterministic`` additionally asks cuDNN for reproducible kernel selection.
    It costs some throughput, so the benchmark harness turns it off: a benchmark
    measures the fast path, and determinism there is not required because timing
    is aggregated over many repeats.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Safe to call unconditionally; a no-op when CUDA is absent.
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create an explicit RNG stream ON ``device``.

    The generator MUST live on the same device as the tensors it will seed:
    ``torch.multinomial`` / ``torch.rand`` with an explicit generator require it, and
    sampling happens on the model's device (the probability vectors are there). So the
    caller passes the model's device -- ``make_generator(seed, device=model.device)``.

    This is device-correct, not device-agnostic: a CUDA generator and a CPU generator
    produce different streams for the same seed, so "same seed, same output" holds
    *per device*, which is what reproducibility needs (a Colab run reproduces on Colab,
    a Mac run on the Mac). The earlier CPU-only default was a latent bug: it agreed
    with tensors trivially on the CPU dev pair but raised a device mismatch the moment
    the model was on CUDA. The default stays ``"cpu"`` only because the CPU test suite
    relies on it; every on-device caller passes its device explicitly, and
    :func:`specdec.sampling.sample_from_probs` asserts the match.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a stable child seed from a base seed and arbitrary labels.

    Used to give each (config, prompt, repeat) its own reproducible stream without
    hand-maintaining a table of seeds. Deterministic across processes and runs --
    which ``hash()`` is not, since PYTHONHASHSEED randomises str hashing.
    """
    import hashlib

    key = "|".join([str(base_seed), *(str(p) for p in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # 2**31 - 1 keeps the value inside the range every backend's seed accepts.
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)
