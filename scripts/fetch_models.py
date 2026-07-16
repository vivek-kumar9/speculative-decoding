#!/usr/bin/env python
"""Pre-populate the HF cache with the weights every config needs.

Run once per machine (``make fetch-models``). The test suite is offline by default
so that its runtime is a property of the code rather than of the network -- which
means the cache has to be filled deliberately, here.

Downloads are resumable: huggingface_hub keeps ``.incomplete`` blobs and picks up
where it left off, so an interrupted run can simply be re-run. That matters on a
slow link -- the dev machine measured ~260 KB/s against the HF CDN, which puts
gpt2-large (~3.1GB) in the multi-hour range.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from specdec.models import CONFIG_DIR, load_config  # noqa: E402

# Everything transformers actually opens. Deliberately narrow: a bare
# snapshot_download also pulls ONNX/TF/Flax variants of the same weights, which on
# a slow link is a large amount of time spent downloading files nothing will read.
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
]

OPTIONAL = {"generation_config.json", "vocab.json", "merges.txt", "tokenizer.json"}


def fetch(repo: str, retries: int = 6) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    for filename in FILES:
        for attempt in range(retries):
            try:
                hf_hub_download(repo_id=repo, filename=filename)
                break
            except EntryNotFoundError:
                if filename in OPTIONAL:
                    break  # not every repo ships every optional file
                raise
            except Exception as exc:  # noqa: BLE001 - retry any transport error
                if attempt == retries - 1:
                    print(f"  FAILED {repo}/{filename}: {type(exc).__name__}: {exc}")
                    raise
                wait = 2**attempt
                print(f"  retry {repo}/{filename} ({type(exc).__name__}), {wait}s...")
                time.sleep(wait)
    print(f"  done: {repo}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="*",
        help="config names to fetch weights for (default: the dev configs)",
    )
    parser.add_argument(
        "--all", action="store_true", help="fetch every config, including benchmark pairs"
    )
    args = parser.parse_args()

    if args.all:
        names = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    elif args.configs:
        names = args.configs
    else:
        # Benchmark weights are large and only ever needed on Colab, so they are
        # not fetched by default onto a laptop with a disk quota.
        names = ["dev-ratio", "dev-fast"]

    repos: list[str] = []
    for name in names:
        cfg = load_config(name)
        for repo in (cfg.draft_model, cfg.target_model):
            if repo not in repos:
                repos.append(repo)

    print(f"fetching weights for configs {names}:")
    for repo in repos:
        print(f"  {repo} ...")
        fetch(repo)

    print("\nAll weights cached. `make test` will now run offline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
