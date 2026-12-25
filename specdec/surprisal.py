"""Contamination probe: measures memorisation per domain from per-token surprisal.

If the model has memorised some domains more than others, acceptance rates go up
unevenly and the alpha vs domain comparison is distorted. This puts a number on it for
each prompt set.

Method
------
For each domain, compute the target's mean per-token surprisal (negative log-likelihood,
in nats) on the prompt set and on a separate held-out set from the same source.

* **within-source delta** = mean_surprisal(prompt set) - mean_surprisal(held-out). If
  the prompts score much lower than the rest of their source, those prompts are probably
  memorised. Near zero is clean.

* **absolute surprisal** across domains. The post-release sets (math, code) can't have
  been seen, so they show the normal level. If a pre-release domain (prose, chat) is far
  below it, the whole source may be memorised even when its within-source delta is ~0.

Surprisal also depends on how predictable a domain is, so neither number is enough
alone. Both are reported.

The final numbers need the Qwen 3B target, which doesn't fit on the 8GB dev machine, so
that run is on Colab (`colab_run_all.py --stage surprisal`). The method is tested on the
Mac with gpt2 (see tests/test_surprisal.py): text the model has memorised must score
lower than text it can't have seen.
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
    prompt_mean_surprisal: float          # nats/token
    holdout_mean_surprisal: float  # same-source held-out (pre-release for prose/chat)
    within_source_delta: float  # prompt - holdout; can't detect a source that is memorised as a whole
    prompt_std: float
    # Same-domain reference written after the release, so the model hasn't seen it.
    # within_source_delta can't detect a source that is memorised as a whole, because
    # the prompts and the held-out set are then both low and the delta is ~0. The
    # post-release reference isn't affected.
    matched_unseen_mean_surprisal: float = float("nan")
    vs_matched_unseen_delta: float = float("nan")  # prompt - matched-unseen; << 0 means memorisation

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "n_prompt": self.n_prompt,
            "n_holdout": self.n_holdout,
            "prompt_mean_surprisal_nats": self.prompt_mean_surprisal,
            "holdout_mean_surprisal_nats": self.holdout_mean_surprisal,
            "within_source_delta_nats": self.within_source_delta,
            "matched_unseen_mean_surprisal_nats": self.matched_unseen_mean_surprisal,
            "vs_matched_unseen_delta_nats": self.vs_matched_unseen_delta,
            "prompt_std_nats": self.prompt_std,
        }


@torch.inference_mode()
def sequence_surprisal(model, tokenizer, text: str) -> float:
    """Mean per-token surprisal (nats) that the model gives to ``text``.

    For each position t>=1, take -log p(token_t | token_<t) and average over the
    sequence. Lower means the text is more predictable to the model, or memorised.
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
                 domain: str, matched_unseen_texts: list[str] | None = None) -> SurprisalResult:
    p_mean, p_std, p_n = _corpus_surprisal(model, tokenizer, prompt_texts)
    h_mean, _, h_n = _corpus_surprisal(model, tokenizer, holdout_texts)
    res = SurprisalResult(
        domain=domain, n_prompt=p_n, n_holdout=h_n,
        prompt_mean_surprisal=p_mean, holdout_mean_surprisal=h_mean,
        within_source_delta=p_mean - h_mean, prompt_std=p_std,
    )
    if matched_unseen_texts:
        m_mean, _, _ = _corpus_surprisal(model, tokenizer, matched_unseen_texts)
        res.matched_unseen_mean_surprisal = m_mean
        res.vs_matched_unseen_delta = p_mean - m_mean
    return res


def probe_all(model, tokenizer, prompts_dir, domains=("prose", "code", "math", "chat")) -> dict:
    """Run the probe on each domain, against a post-release reference from the same domain.

    For domains with a ``{domain}_ref_post.jsonl`` (prose and chat), the main metric is
    ``vs_matched_unseen_delta``: prompt surprisal minus the surprisal of unseen text of
    the same domain and style. The held-out set can't detect a source memorised as a
    whole, and comparing across domains would mix memorisation with how predictable a
    domain is. math and code are post-release already, so they have no reference file.
    """
    import json
    from pathlib import Path

    prompts_dir = Path(prompts_dir)

    def _load(name):
        path = prompts_dir / name
        if not path.exists():
            return None
        return [json.loads(l)["text"] for l in path.read_text().splitlines() if l.strip()]

    # Saved with every number. The prose reference is only weakly guaranteed to be
    # unseen (the Gutenberg posting date is not the date of writing), so a clean prose
    # delta doesn't prove there is no contamination.
    strength = {
        "prose": "register-matched, weak unseen guarantee (Gutenberg posting date, not "
                 "authorship). Only detects heavy memorisation; a clean delta is not "
                 "evidence of no contamination",
        "chat": "register-matched (informal human Q&A), post-release reference",
        "math": "prompts already post-release (unseen); no memorisation to detect",
        "code": "prompts already post-release (unseen); no memorisation to detect",
    }
    results = {}
    for d in domains:
        matched = _load(f"{d}_ref_post.jsonl")     # same-domain post-release, if present
        res = probe_domain(model, tokenizer, _load(f"{d}.jsonl"),
                           _load(f"{d}_holdout.jsonl"), d, matched_unseen_texts=matched)
        row = res.to_dict()
        row["probe_strength"] = strength.get(d, "unspecified")
        results[d] = row
    return {"by_domain": results, "note": (
        "Memorisation signal is vs_matched_unseen_delta (same-domain post-release "
        "anchor) for prose/chat; << 0 flags whole-source memorisation. within_source"
        "_delta is a secondary, weaker signal. math/code have no anchor (already "
        "unseen). Read each domain's probe_strength before trusting its delta.")}
