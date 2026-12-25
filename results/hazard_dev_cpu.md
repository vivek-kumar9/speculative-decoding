# Hazard analysis of accepted length (dev pair, CPU)

**Preliminary:** only 12 prompts. To be replaced by a Colab run. Known problems:

1. 12 clusters is too few. The between-prompt alpha SD has ~21% relative SE, and the cluster
   bootstrap intervals are too narrow below ~30 clusters. `benchmarks/prompts/` has ~200 prompts.
2. Clamped iterations were excluded afterwards, which is a selection effect. `DecodeConfig` now has
   `max_iterations`, so nothing is clamped.
3. It ran on the Mac, where swapping made it take 2 hours. There is no timing in this study, so it can
   run on any machine.

Setup: distilgpt2 -> gpt2, fp32, sdpa, CPU, temperature=1.0, 12 prompts x 3 seeds x 256 tokens, M1
MacBook Air. `"publishable": false`, contains no timing. Counts and probabilities don't depend on the
hardware. Raw data: `hazard_dev_cpu.json`.

## Result

The accepted lengths are over-dispersed, more so at larger gamma. On this pair that comes from
differences between prompts (a mixture). Within-prompt autocorrelation could not be shown. Pooling all
prompts would have suggested the opposite.

## Excess full-accepts (clean iterations only)

| gamma | iterations | clamped excluded | alpha_hat | p_hat_gamma | alpha_hat^gamma | excess |
|---|---|---|---|---|---|---|
| 4 | 3501 | 53 (1.5%) | 0.6778 | 0.2166 | 0.2111 | **+2.6%** |
| 6 | 3138 | 76 (2.4%) | 0.6891 | 0.1159 | 0.1071 | **+8.2%** |

There are more full accepts than the geometric model predicts, and the excess grows with gamma. Zero
accepts are also slightly more common (+0.7% / +0.5%).

An earlier estimate, worked out from means that included clamped iterations, gave +7.7% / +17.6%. The
identity behind it doesn't hold with clamped iterations, so it was ~2-3x too high. The direct measurement above
replaces it.

## Within prompts and between prompts

| gamma | trend within prompt (95% CI) | trend pooled (95% CI) | between-prompt alpha SD |
|---|---|---|---|
| 4 | +0.0157 [-0.0133, +0.0452] | +0.0279 [-0.0027, +0.0586] | 0.0601 |
| 6 | +0.0333 [-0.0099, +0.0739] | **+0.0515 [+0.0056, +0.0917]** | 0.0612 |

At gamma=6 the pooled trend CI excludes zero, but the within-prompt CI includes zero at both gammas. The
pooled trend is too high because iterations that reach position k come more from the easy prompts, and
the prompts do differ: alpha per prompt is 0.57-0.75 (SD ~0.06). A mixture of geometrics is always
over-dispersed, which fits the excess of full accepts seen here.

Constant-hazard chi-square: p=0.256 (gamma=4), p=0.148 (gamma=6). These assume independent iterations,
so the cluster-bootstrap CIs are the ones to use.

## Hazard profiles

gamma=6, alpha_k = P(accept at k | reached k):

| k | within-prompt | pooled | reached |
|---|---|---|---|
| 1 | 0.6874 | 0.6790 | 3062 |
| 2 | 0.6857 | 0.6816 | 2079 |
| 3 | 0.6852 | 0.6881 | 1417 |
| 4 | 0.7021 | 0.7067 | 975 |
| 5 | 0.7009 | 0.7054 | 689 |
| 6 | 0.7208 | 0.7305 | 486 |

Both rise, and the pooled one rises faster, as expected for a mixture.

## Limitations

- 12 prompts is few, so the within-prompt CIs are wide. This shows that the pooled trend is confounded.
  It can't show whether there is a small within-prompt effect. More prompts would help, more tokens
  wouldn't.
- distilgpt2 is distilled from gpt2, so the two agree unusually often and are the least likely pair to
  show autocorrelation. Qwen still has to be tested (Phase 6).
- Only temperature=1.0 was tested.
