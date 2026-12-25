# Benchmark prompt sets: sources

Four domains with 50 prompts each, built by `benchmarks/build_prompts.py`. Every row in the
`.jsonl` files has its own `source`, `license`, `provenance` and `post_release` fields. This file
is the summary.

## Why the sources matter

Two things could distort the results:

1. **Model-generated prompts raise α.** A draft model finds LLM-style text easy to continue, so α
   would measure how predictable synthetic text is. None of these prompts are model-generated. They
   are human or task text. The math set uses hand-written templates filled with random numbers.

2. **Memorised text raises α, and not by the same amount in every domain.** Qwen has seen GSM8K and
   popular stdlib code far more often than obscure prose, so α per domain would partly measure
   memorisation. The sources were chosen to avoid this, and a surprisal probe
   (`specdec/surprisal.py`) measures what is left.

## Cutoff

Qwen2.5 has no published pretraining cutoff date. The technical report (arXiv:2412.15115) and the
release blog give 18T tokens but no date. The weights were released on **2024-09-19**, so anything
created after that can't have been seen. This is what `post_release` means here.

## Sources

| Domain | Source | License | Contamination |
| --- | --- | --- | --- |
| math | Arithmetic from hand-written templates with random numbers | CC0 | Unseen, because the numbers are new |
| code | MIT/Apache Python repos created after 2024-09-19, via the GitHub API | MIT/Apache-2.0 | Unseen, because the repos are newer than the release |
| prose | Lesser-known public-domain Project Gutenberg texts | Public Domain (US) | Pre-release. Chosen over well-known classics because they should be memorised less |
| chat | OpenAssistant OASST1 human prompter turns (English) | Apache-2.0 | Pre-release. Written by people, not taken from ShareGPT or model output |

math and code are clean by construction. prose and chat are pre-release, because post-release text
with an open license is hard to find for them. For these two the probe measures memorisation. See
`specdec/surprisal.py`, and `scripts/colab_run_all.py --stage surprisal` for the Qwen numbers.

### Post-release references for the probe

Each set comes with a separate held-out sample from the same source (`{domain}_holdout.jsonl`). It
can't detect a source that was memorised as a whole: the prompts and the held-out text would both
score low, and their delta would be ~0.

So prose and chat also have a reference from the same domain that is newer than the release
(`{domain}_ref_post.jsonl`). The main metric is `vs_matched_unseen_delta`, the prompt surprisal
minus the surprisal of that reference. A value well below 0 means memorisation. math and code are
not used as the reference, because that would mix memorisation with how predictable each domain is.

| domain | post-release reference | style match | limitation |
| --- | --- | --- | --- |
| prose | Project Gutenberg books posted after 2024-09-19 (public domain) | good: same source and literary style | "Posted" is the digitisation date. The works are old, so they are unseen only if they weren't on Gutenberg when the training data was collected. This is weaker than "created after" |
| chat | Recent questions from the Wikipedia Teahouse, Help desk and Reference desk (CC BY-SA) | good: informal questions from people | closest post-release text available |

The references have about the same length as the prompts (median ~21 Qwen tokens).

An earlier version used modern Wikipedia prose as the prose reference. Expository text has lower
surprisal than literary text, which hides memorisation: a memorised literary set could look clean.
So the reference is now literary prose from Gutenberg as well. Because its unseen guarantee is weak,
the prose rows in every results file carry a note (`probe_strength`), and a clean prose delta
doesn't prove that there is no contamination.

## Length

If prompt length differed by domain, the comparison would mix difficulty with length. All prompts
are filtered to **15-30 Qwen tokens** and sampled towards the same median:

| Domain | median | p25 | p75 | min | max |
| --- | --- | --- | --- | --- | --- |
| math | 23.0 | 20 | 25 | 16 | 25 |
| code | 21.0 | 18 | 23 | 16 | 26 |
| prose | 22.0 | 19 | 24 | 16 | 26 |
| chat | 19.5 | 17 | 22 | 16 | 26 |

The medians are within 3.5 tokens of each other. The raw distribution is in `_length_summary.json`.

## Chat template

Qwen2.5 is an instruct model, so the benchmark wraps every prompt in its chat template at load time,
in all four domains. The `.jsonl` files hold the raw text. To check that the template affects all
domains about equally, Phase 5 measures α with and without it on a small subset.

## Rebuild

```bash
python benchmarks/build_prompts.py          # rebuilds all four sets
```

The result is deterministic for the same sources. GitHub, Gutenberg and OASST content can change over
time, so each row records its exact origin.
