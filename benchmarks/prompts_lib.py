"""Shared code for building the benchmark prompt sets.

Two things could distort the results:

1. Contamination. Prompts must be real human or task text and never model-generated. A
   draft model finds LLM-style text easy to continue, so generated prompts would raise
   the acceptance rate. Memorised text also raises it, and by different amounts per
   domain (Qwen has seen GSM8K and popular stdlib code far more than obscure prose),
   which would distort the alpha vs domain comparison. Qwen2.5 has no published cutoff
   date. Its weights were released on 2024-09-19, so anything created after that can't
   have been seen.

2. Length. If prompt length differs by domain, the comparison mixes difficulty with
   length. All prompts are filtered to a common range of Qwen tokens, and the length
   distribution of each set is saved.

Every prompt row records where it came from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
QWEN_RELEASE = "2024-09-19"  # weights release date (there is no official cutoff)

# Common length range in Qwen tokens, and a target median. The builders sample towards
# TARGET_MEDIAN so the domains end up with similar medians. Otherwise code signatures
# would be short and math templates long. The remaining spread is in
# _length_summary.json.
MIN_TOKENS = 15
MAX_TOKENS = 30
TARGET_MEDIAN = 21
CORE_HALFWIDTH = 5     # prefer prompts within +/- this of the target median

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass
class Prompt:
    text: str
    domain: str
    source: str
    license: str
    provenance: str          # exact origin: repo@commit, gutenberg id, template id, oasst id
    post_release: bool  # created after the 2024-09-19 Qwen2.5 release
    n_tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN_MODEL)


def _n_tokens(tokenizer, text: str) -> int:
    # No special tokens: this is the raw prompt length, without the chat template.
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def finalize_set(
    domain: str,
    candidates: Iterable[Prompt],
    tokenizer,
    target: int = 50,
    seed: int = 1234,
    holdout: int = 50,
) -> tuple[list[Prompt], list[Prompt]]:
    """Tokenize, filter by length, remove duplicates, and split into (prompt set, held-out
    set).

    The held-out set is a separate sample from the same source, used by the surprisal
    probe. For post-release sources (math/code) it is unseen and gives the baseline
    surprisal. For pre-release sources (prose/chat) it shows whether the chosen prompts
    are memorised more than the rest of their source. The result depends only on the
    candidate order and the seed. Raises if fewer than ``target`` prompts are left.
    """
    import random

    seen: set[str] = set()
    kept: list[Prompt] = []
    for p in candidates:
        text = p.text.strip()
        if not text:
            continue
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        n = _n_tokens(tokenizer, text)
        if not (MIN_TOKENS <= n <= MAX_TOKENS):
            continue
        seen.add(key)
        p.text = text
        p.n_tokens = n
        kept.append(p)

    if len(kept) < target:
        raise ValueError(
            f"{domain}: only {len(kept)} prompts survived length-filtering to "
            f"[{MIN_TOKENS},{MAX_TOKENS}] tokens, need {target}. Widen the source, "
            "not the band. The band keeps domains comparable."
        )

    # Sample from a narrow range around TARGET_MEDIAN first, so all domains have similar
    # medians. Use the wider range only if there aren't enough.
    rng = random.Random(seed)
    core = [p for p in kept if abs(p.n_tokens - TARGET_MEDIAN) <= CORE_HALFWIDTH]
    rest = [p for p in kept if abs(p.n_tokens - TARGET_MEDIAN) > CORE_HALFWIDTH]
    rng.shuffle(core)
    rng.shuffle(rest)
    ordered = core + rest
    chosen = ordered[:target]
    held = ordered[target:target + holdout]     # disjoint same-source reference
    rng.shuffle(chosen)
    return chosen, held


def write_set(domain: str, prompts: list[Prompt]) -> Path:
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PROMPTS_DIR / f"{domain}.jsonl"
    with path.open("w") as fh:
        for p in prompts:
            fh.write(json.dumps(p.to_json()) + "\n")
    return path


def length_stats(prompts: list[Prompt]) -> dict[str, float]:
    import statistics

    lens = sorted(p.n_tokens for p in prompts)
    return {
        "n": len(lens),
        "min": lens[0],
        "median": statistics.median(lens),
        "max": lens[-1],
        "mean": round(statistics.mean(lens), 1),
        "p25": lens[len(lens) // 4],
        "p75": lens[3 * len(lens) // 4],
    }
