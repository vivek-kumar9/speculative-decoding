# Benchmark prompt sets — provenance

Four domains × 50 prompts, built by `benchmarks/build_prompts.py` (data-prep only —
no model generation, no α/speedup numbers were produced here). Every prompt row in
the `.jsonl` files carries its own `source`, `license`, `provenance`, and
`post_release` flag; this file is the summary and the rationale.

## Why provenance is a correctness issue, not formatting

Two confounds would silently corrupt the headline results:

1. **Model-generated prompts inflate α.** If an LLM writes the prompts, the draft
   finds LLM-flavoured continuations easy, so α measures "how predictable is
   synthetic text" rather than workload difficulty. **None of these sets are
   model-generated.** Every prompt is genuine human or task text (the math set is
   templated by hand and filled with random numbers — human-structured, not
   LLM-prose).

2. **Memorization inflates α *unevenly across domains*.** Qwen has surely seen
   GSM8K and popular stdlib far more than obscure prose, so per-domain α would
   partly measure per-domain memorization depth — corrupting the exact α-vs-domain
   comparison the ablation makes. Length is controlled (below); memorization is the
   subtler confound because it *correlates with the axis under study*. So sources
   lean uncontaminated **and** domain-uncorrelated, and a surprisal probe
   (`specdec/surprisal.py`) *measures* residual memorization per set rather than
   only disclaiming it.

## Cutoff

Qwen2.5 **publishes no explicit pretraining cutoff date** (checked: the technical
report arXiv:2412.15115 and the release blog state 18T tokens but no calendar
cutoff). The open weights were released **2024-09-19**, which is a hard upper bound:
anything created after that date is guaranteed unseen. That is the `post_release`
bar used throughout.

## Sources

| Domain | Source | License | Contamination posture |
| --- | --- | --- | --- |
| **math** | Self-generated templated arithmetic (hand-written templates, random numbers) | CC0 | **Guaranteed unseen** — freshly randomised. Human-structured, not LLM-prose. |
| **code** | MIT/Apache Python repos **created after 2024-09-19**, via GitHub API | MIT/Apache-2.0 | **Guaranteed unseen** — repos postdate the release. Also less-canonical than stdlib. |
| **prose** | Obscure public-domain Project Gutenberg texts | Public Domain (US) | Pre-release, but **low-popularity** → shallow memorization; chosen over canonical classics deliberately. |
| **chat** | OpenAssistant OASST1 human *prompter* turns (English) | Apache-2.0 | Pre-release; human-written (not ShareGPT/model output). The hardest domain to source post-release permissively — the surprisal probe measures its memorization. |

Two of four sets are contamination-free by construction; the other two are
pre-release but chosen to minimise and (via the probe) quantify memorization. This
does not perfectly decorrelate contamination from domain — that is not achievable
permissively for prose/chat — so the probe turns the residual into a measured number
rather than an assumption. See `specdec/surprisal.py` and (for the Qwen numbers)
`scripts/colab_run_all.py --stage surprisal`.

## Length (controlled)

If prompt length varied with domain, α-vs-domain would confound difficulty with
length. All prompts are filtered to **15–30 Qwen tokens** and sampled toward a common
target median so the per-domain distributions overlap:

| Domain | median | p25 | p75 | min | max |
| --- | --- | --- | --- | --- | --- |
| math | 23.0 | 20 | 25 | 16 | 25 |
| code | 21.0 | 18 | 23 | 16 | 26 |
| prose | 22.0 | 19 | 24 | 16 | 26 |
| chat | 19.5 | 17 | 22 | 16 | 26 |

Median spread is 3.5 tokens with heavily overlapping IQRs — "roughly constant across
domains", as required. Raw distribution in `_length_summary.json`.

## Chat template

Qwen2.5 is an instruct model; real usage wraps the user turn in its chat template.
The benchmark applies the template **uniformly across all four domains** at load time
(the prompt `.jsonl` store raw text). Applying it uniformly makes it common-mode, so
it does not confound the cross-domain comparison — but "common-mode" is a claim, so
**Phase 5 verifies it**: on a small subset it measures α with and without the template
per domain; a roughly constant template effect confirms common-mode, a varying one is
itself a finding.

## Reproduce

```bash
python benchmarks/build_prompts.py          # rebuilds all four sets
```
Deterministic given the sources (GitHub/Gutenberg/OASST content can drift over time;
each row records its exact origin so a given set is auditable).
