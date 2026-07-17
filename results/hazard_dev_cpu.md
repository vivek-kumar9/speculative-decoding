# Hazard analysis of accepted-length: dev pair, CPU
# STATUS: PRELIMINARY, G=12 CLUSTERS. SUPERSEDED BY A COLAB RE-RUN.
#
# Retained for the record, not for citation. Three known defects:
#   1. G=12 clusters. The between-prompt alpha SD -- the exact quantity the
#      decomposition exists to estimate -- carries ~21% relative SE at G=12, and
#      the pairs cluster bootstrap under-covers below ~30 clusters. A mixture is
#      being inferred from 12 draws. benchmarks/prompts/ has ~200; use them.
#   2. Clamped iterations were EXCLUDED rather than prevented. Excluding conditions
#      the sample on "not the final iteration" -- a selection effect. DecodeConfig
#      now has max_iterations, which removes clamping at the source.
#   3. Run on the Mac, where 2 hours was swap rather than compute. The study
#      contains no timing, so nothing about it needed that machine.

Provenance: distilgpt2 -> gpt2, fp32, sdpa, CPU, temperature=1.0, 12 prompts x 3
seeds x 256 tokens, M1 MacBook Air. `"publishable": false` -- contains NO timing.
Counts, rates and probabilities are hardware-independent. Raw: `hazard_dev_cpu.json`.

## Headline

Over-dispersion IS present, and it grows with gamma -- but on this pair it is
attributable to **between-prompt heterogeneity (a mixture)**, not to demonstrable
**within-prompt autocorrelation**. Pooling the two would have reported the opposite.

## Excess full-accepts (clean iterations only)

| gamma | iterations | clamped excluded | alpha_hat | p_hat_gamma | alpha_hat^gamma | excess |
|---|---|---|---|---|---|---|
| 4 | 3501 | 53 (1.5%) | 0.6778 | 0.2166 | 0.2111 | **+2.6%** |
| 6 | 3138 | 76 (2.4%) | 0.6891 | 0.1159 | 0.1071 | **+8.2%** |

Direction confirmed: excess full-accepts, growing with gamma. The zero-accept tail
is also fractionally heavy (+0.7% / +0.5%), consistent with over-dispersion but far
smaller than the full-accept excess.

Note the magnitudes are ~2-3x SMALLER than a back-out from the contaminated means
suggested (+7.7% / +17.6%). That back-out assumed no clamped iterations; with them
present the estimating-equation identity does not hold and alpha_hat is itself
shifted, so the back-out overstated the effect. Clean direct measurement supersedes it.

## The decomposition, which changes the conclusion

| gamma | trend WITHIN prompt (95% CI) | trend POOLED (95% CI) | between-prompt alpha SD |
|---|---|---|---|
| 4 | +0.0157 [-0.0133, +0.0452] | +0.0279 [-0.0027, +0.0586] | 0.0601 |
| 6 | +0.0333 [-0.0099, +0.0739] | **+0.0515 [+0.0056, +0.0917]** | 0.0612 |

At gamma=6 the **pooled** trend CI excludes zero -- pooling would have declared
within-prompt autocorrelation significant. The **within-prompt** CI straddles zero
at both gammas. The pooled estimate is inflated because survivors to position k skew
toward the easy prompts, and the prompts genuinely differ: per-prompt alpha spans
0.57-0.75 (SD ~0.06). A mixture of geometrics is over-dispersed by construction, and
that is the mechanism the excess full-accepts are consistent with here.

Naive constant-hazard chi-square: p=0.256 (gamma=4), p=0.148 (gamma=6). These are
anti-conservative under clustering and are reported only for completeness; the
cluster-bootstrap CIs are the inferential statement.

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

Both rise; pooled rises faster, which is the mixture's signature.

## Limitations

- **12 prompt clusters is few.** The cluster bootstrap resamples prompts, so the
  within-prompt CIs are wide *because* there are only 12 units. This analysis can
  rule the pooled estimate out as confounded; it cannot rule a modest within-prompt
  effect in or out. More prompts, not more tokens, is what would buy power.
- The dev pair is **distilled** (distilgpt2 from gpt2), so it is unusually well
  aligned and the least likely pair to show autocorrelation. Qwen at benchmark
  scale is the real question -- Phase 6.
- temperature=1.0 only. The temperature sweep may move both mechanisms.
