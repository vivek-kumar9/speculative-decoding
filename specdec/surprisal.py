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
    prompt_mean_surprisal: float          # nats/token
    holdout_mean_surprisal: float         # same-SOURCE held-out (pre-release for prose/chat)
    within_source_delta: float            # prompt - holdout; blind to whole-source memorisation
    prompt_std: float
    # Same-DOMAIN, guaranteed-unseen (post-release) reference. This is the metric that
    # actually catches whole-source memorisation, which within_source_delta cannot:
    # if the whole pre-release source is memorised, both prompt and held-out are
    # depressed and their delta is ~0, but the post-release reference is NOT depressed.
    matched_unseen_mean_surprisal: float = float("nan")
    vs_matched_unseen_delta: float = float("nan")   # prompt - matched-unseen; << 0 flags memorisation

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
    """Run the probe over each domain, using a SAME-DOMAIN post-release anchor.

    For a domain with a ``{domain}_ref_post.jsonl`` (the pre-release domains prose and
    chat), the headline metric is ``vs_matched_unseen_delta`` -- prompt-set surprisal
    minus the surprisal of same-domain, same-register, guaranteed-unseen text. Unlike
    the within-source held-out (blind to whole-source memorisation) and unlike a
    cross-domain anchor (which confounds memorisation with domain predictability),
    this isolates memorisation. Post-release domains (math, code) have no ref file
    and no memorisation to catch -- their prompts are already unseen.
    """
    import json
    from pathlib import Path

    prompts_dir = Path(prompts_dir)

    def _load(name):
        path = prompts_dir / name
        if not path.exists():
            return None
        return [json.loads(l)["text"] for l in path.read_text().splitlines() if l.strip()]

    # Probe strength travels WITH the number, not just in PROVENANCE: a clean prose
    # delta must never be read as strong evidence of no contamination, because its
    # reference has only a weak unseen guarantee (Gutenberg posting date != authorship).
    strength = {
        "prose": "register-matched, WEAK unseen guarantee (Gutenberg posting date, not "
                 "authorship) -- GROSS-MEMORISATION TRIPWIRE ONLY; a clean delta is NOT "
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
