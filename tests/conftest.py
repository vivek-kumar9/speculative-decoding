"""Shared test configuration.

Hermetic by default
-------------------
The suite runs with ``HF_HUB_OFFLINE=1`` unless told otherwise. This is not a
micro-optimisation. Measured on the dev machine, the same 101 tests take:

    ~31s   with HF_HUB_OFFLINE=1   (cached weights, no network)
    ~360s  without it              (every from_pretrained does a metadata roundtrip)

The compute is identical; the ~11x difference is entirely network latency. Without
this, "does the suite fit in 5 minutes?" would be a question about the developer's
connection rather than about the code, and the answer would change from cafe to
cafe. A correctness suite whose runtime depends on the network is one people stop
running.

Set ``SPECDEC_ALLOW_DOWNLOAD=1`` to permit fetching (see ``make fetch-models``).
"""

from __future__ import annotations

import os

import pytest

# Must be set before transformers/huggingface_hub read it at import time.
if os.environ.get("SPECDEC_ALLOW_DOWNLOAD") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# The suite is CPU-only by policy: correctness must not depend on a backend whose
# numerics this project does not validate. MPS fp16 in particular has accumulation
# quirks that would make the chi-square test flake intermittently -- and an
# intermittent correctness failure costs days to diagnose and teaches nothing.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def is_cached(repo: str) -> bool:
    """Whether ``repo``'s weights are already in the local HF cache."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, "model.safetensors"), str)


def require_model(repo: str) -> None:
    """Skip the calling test unless ``repo``'s weights are cached locally.

    Checked per-model rather than as one blanket gate: gpt2 (124M) downloads in
    minutes while gpt2-large (774M) can take hours on a slow link, and the tests
    that only need gpt2 -- including the greedy-parity gate -- should not be held
    hostage to a large download they never touch.

    The message is actionable on purpose. A bare connection-error traceback from
    inside huggingface_hub tells a reader nothing about what to do next.
    """
    if os.environ.get("SPECDEC_ALLOW_DOWNLOAD") == "1":
        return
    if not is_cached(repo):
        pytest.skip(
            f"weights for {repo!r} are not cached; run `make fetch-models` "
            "(the suite is offline by default -- see tests/conftest.py)"
        )


@pytest.fixture(scope="session", autouse=True)
def _seed_everything():
    """Pin the global RNG once per session.

    Tests that care about a specific stream thread their own explicit generator;
    this only covers incidental randomness (model init, library internals).
    """
    from specdec.seeding import set_global_seed

    set_global_seed(1234)
