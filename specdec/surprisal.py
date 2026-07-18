"""Contamination probe: measure per-domain memorization via per-token surprisal.

Memorization inflates acceptance rate unevenly across domains and so corrupts the
alpha-vs-domain ablation. This turns "contamination is a stated limitation" into a
measured quantity per set.

Method
------
For each domain, compute the target's mean per-token surprisal (negative
log-likelihood, in nats) on the prompt set and on a DISJOINT same-source held-out
set. Two readings:

* **within-source delta** = mean_surprisal(prompt set) - mean_surprisal(held-out).
  Anomalously low prompt-set surprisal relative to its own source population flags
  that the chosen prompts specifically are memorised. Near zero is clean.

* **absolute surprisal**, compared across domains. The post-release sets (math,
  code) are surely unseen and anchor the "normal, unmemorised" surprisal level; a
  pre-release domain (prose, chat) sitting far BELOW that anchor is a sign the whole
  source is memorised, even if its within-source delta is ~0.

Neither reading alone is decisive -- surprisal also reflects intrinsic domain
predictability -- which is exactly why both are reported rather than reduced to a
single verdict. The probe FLAGS; it does not adjudicate.

The definitive numbers require the Qwen *target* (3B), which does not fit on the
8GB dev machine, so the real run is on Colab (`colab_run_all.py --stage surprisal`).
This module is model-agnostic and is methodology-validated on the Mac with gpt2
(see tests/test_surprisal.py): a string the model has surely memorised must score
lower surprisal than surely-unseen text.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SurprisalResult:
    domain: str
    n_prompt: int
    n_holdout: int
    prompt_mean_surprisal: float      # nats/token
    holdout_mean_surprisal: float
    within_source_delta: float        # prompt - holdout; << 0 flags memorised prompts
    prompt_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "n_prompt": self.n_prompt,
            "n_holdout": self.n_holdout,
            "prompt_mean_surprisal_nats": self.prompt_mean_surprisal,
            "holdout_mean_surprisal_nats": self.holdout_mean_surprisal,
            "within_source_delta_nats": self.within_source_delta,
            "prompt_std_nats": self.prompt_std,
        }


@torch.inference_mode()
def sequence_surprisal(model, tokenizer, text: str) -> float:
    """Mean per-token surprisal (nats) the model assigns to ``text``.

    Standard teacher-forced NLL: for each position t>=1 take -log p(token_t | token_<t)
    under the model, average over the sequence. Lower = the model finds the text more
    predictable (or has memorised it).
    """
    device = next(model.parameters()).device
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    if ids.shape[1] < 2:
        return float("nan")
    logits = model(input_ids=ids).logits[0]          # (T, V)
    logprobs = torch.log_softmax(logits[:-1].float(), dim=-1)
    targets = ids[0, 1:]
    token_nll = -logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_nll.mean().item()


def _corpus_surprisal(model, tokenizer, texts: list[str]) -> tuple[float, float, int]:
    vals = [sequence_surprisal(model, tokenizer, t) for t in texts]
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan"), 0
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
    return mean, math.sqrt(var), len(vals)


def probe_domain(model, tokenizer, prompt_texts: list[str], holdout_texts: list[str],
                 domain: str) -> SurprisalResult:
    p_mean, p_std, p_n = _corpus_surprisal(model, tokenizer, prompt_texts)
    h_mean, _, h_n = _corpus_surprisal(model, tokenizer, holdout_texts)
    return SurprisalResult(
        domain=domain, n_prompt=p_n, n_holdout=h_n,
        prompt_mean_surprisal=p_mean, holdout_mean_surprisal=h_mean,
        within_source_delta=p_mean - h_mean, prompt_std=p_std,
    )


def probe_all(model, tokenizer, prompts_dir, domains=("prose", "code", "math", "chat")) -> dict:
    """Run the probe over every domain's {domain}.jsonl vs {domain}_holdout.jsonl.

    Returns a dict keyed by domain plus a cross-domain reading: the post-release
    sets (math, code) are surely unseen and anchor the normal surprisal level, so a
    pre-release domain far below that anchor is flagged.
    """
    import json
    from pathlib import Path

    prompts_dir = Path(prompts_dir)

    def _load(name):
        path = prompts_dir / name
        return [json.loads(l)["text"] for l in path.read_text().splitlines() if l.strip()]

    results = {}
    for d in domains:
        res = probe_domain(model, tokenizer, _load(f"{d}.jsonl"), _load(f"{d}_holdout.jsonl"), d)
        results[d] = res.to_dict()

    # Cross-domain anchor: mean surprisal of the surely-unseen post-release sets.
    anchor_domains = [d for d in ("math", "code") if d in results]
    anchor = (sum(results[d]["prompt_mean_surprisal_nats"] for d in anchor_domains)
              / len(anchor_domains)) if anchor_domains else float("nan")
    for d in domains:
        results[d]["below_unseen_anchor_nats"] = results[d]["prompt_mean_surprisal_nats"] - anchor
    return {"anchor_unseen_surprisal_nats": anchor, "by_domain": results}
