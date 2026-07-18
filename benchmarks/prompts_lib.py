"""Shared plumbing for building the benchmark prompt sets.

The prompt sets are a *correctness* deliverable, not formatting: two confounds are
easy to introduce and expensive to find after a sweep runs on top of them.

1. Provenance / contamination. Prompts must be genuine human/task text, never
   model-generated -- an LLM writing the prompts inflates acceptance rate because
   the draft finds LLM-flavoured continuations easy, so alpha would measure "how
   predictable is synthetic text" instead of workload difficulty. Worse,
   memorization inflates alpha *unevenly* across domains (Qwen has surely seen
   GSM8K and popular stdlib far more than obscure prose), which corrupts the exact
   alpha-vs-domain comparison the ablation makes. So sources lean uncontaminated
   AND domain-uncorrelated. Qwen2.5 publishes no explicit cutoff; its weights were
   released 2024-09-19, so material created after that is the surely-unseen bar.

2. Length. If prompt length varies with domain, the cross-domain alpha comparison
   confounds difficulty with length. Every prompt is filtered to a common Qwen-token
   band and the per-set length distribution is recorded so a reader can see the
   domains are comparable.

Every prompt row carries its own provenance so the set is auditable downstream.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
QWEN_RELEASE = "2024-09-19"     # weights release; the surely-unseen bar (no official cutoff)

# Common Qwen-token length band + a target median. A realistic prefix, held roughly
# constant across domains so alpha-vs-domain is not confounded by length. The
# builders sample toward TARGET_MEDIAN so the per-domain medians converge rather than
# each domain sitting at its own natural length (code signatures short, math templates
# long). The residual spread is reported in _length_summary.json.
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
    post_release: bool       # created after the 2024-09-19 Qwen2.5 release (surely unseen)
    n_tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN_MODEL)


def _n_tokens(tokenizer, text: str) -> int:
    # No special tokens: we measure the raw prompt length, not template overhead.
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def finalize_set(
    domain: str,
    candidates: Iterable[Prompt],
    tokenizer,
    target: int = 50,
    seed: int = 1234,
    holdout: int = 50,
) -> tuple[list[Prompt], list[Prompt]]:
    """Tokenize, length-filter, dedupe, and split into (prompt set, held-out ref).

    The held-out set is a DISJOINT sample from the same source, used by the
    surprisal probe as a same-register reference: for post-release sources
    (math/code) it is genuinely unseen and gives the baseline surprisal directly;
    for pre-release sources (prose/chat) it detects whether the chosen prompts are
    anomalously memorised relative to their source population. Deterministic given
    the candidate order and seed. Raises if fewer than ``target`` survive.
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
            "not the band -- the band keeps domains comparable."
        )

    # Length-matched sampling: take from a core band around TARGET_MEDIAN first, so
    # every domain's median lands near the same value instead of at its own natural
    # length. Fall back to the wider band only if the core is too thin.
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
