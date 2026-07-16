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
    """Create an explicit RNG stream.

    Sampling generators live on CPU even when the model is on GPU. ``multinomial``
    with an explicit generator requires the generator's device to match the
    tensor's, and CPU-side sampling keeps the RNG stream identical across
    backends -- so a seed reproduces the same token sequence on CUDA, MPS and CPU
    alike. The cost is one small device-to-host copy of the probability vector per
    sampling step, which is negligible against a transformer forward pass.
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
