"""Shared test configuration.

The suite runs with ``HF_HUB_OFFLINE=1`` unless told otherwise. On the dev machine, the
same 101 tests take:

  ~31s   with HF_HUB_OFFLINE=1   (cached weights, no network)
  ~360s  without it              (every from_pretrained checks metadata online)

The ~11x difference is only network latency. Offline, whether the
suite fits in 5 minutes depends on the code and not on the connection.

Set ``SPECDEC_ALLOW_DOWNLOAD=1`` to allow downloads (see ``make fetch-models``).
"""

from __future__ import annotations

import os

import pytest

# Must be set before transformers/huggingface_hub is imported.
if os.environ.get("SPECDEC_ALLOW_DOWNLOAD") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# The suite only uses the CPU. fp16 accumulation on MPS could make the chi-square test
# fail now and then, and such failures are slow to track down.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def is_cached(repo: str) -> bool:
    """Whether ``repo``'s weights are already in the local HF cache."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, "model.safetensors"), str)


def require_model(repo: str) -> None:
    """Skip the calling test unless ``repo``'s weights are cached locally.

    Checked per model, so a test that only needs gpt2 still runs when other weights are
    missing. The message says what to do, which a connection error from huggingface_hub
    wouldn't.
    """
    if os.environ.get("SPECDEC_ALLOW_DOWNLOAD") == "1":
        return
    if not is_cached(repo):
        pytest.skip(
            f"weights for {repo!r} are not cached; run `make fetch-models` "
            "(the suite is offline by default, see tests/conftest.py)"
        )


@pytest.fixture(scope="session", autouse=True)
def _seed_everything():
    """Set the global RNG once per session.

    Tests that need a specific stream use their own generator. This only covers
    incidental randomness such as model init.
    """
    from specdec.seeding import set_global_seed

    set_global_seed(1234)
