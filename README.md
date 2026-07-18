# Speculative Decoding

A from-scratch implementation of speculative decoding, built to be measured rather
than demoed. The decoding loop is written directly against an explicit KV cache —
no `model.generate(assistant_model=...)`, no library speculative path.

**Status: Phases 0–3 complete on the correctness side (Tier 0/1 analytic + Monte
Carlo, Tier 2 shadow check, all green on the Mac). No benchmark has been run yet, so
this README contains no performance numbers. Every `TODO` below is a run that has
not happened.**

---

## The algorithm

Autoregressive decoding is memory-bandwidth bound at batch 1: generating one token
requires streaming every model parameter through the accelerator, so the time per
token is set by model size divided by memory bandwidth, almost regardless of how
much arithmetic the chip could do. The FLOPs sit idle.

Speculative decoding spends those idle FLOPs. A small **draft** model proposes γ
tokens cheaply; the large **target** model then checks all of them *in a single
forward pass*, and a rejection-sampling rule decides how many to keep — while
provably preserving the target model's exact output distribution.

**Notation.** Following Leviathan et al.: `p` is the target, `q` is the draft.
(Chen et al. use the opposite convention — their `q` is the target. Mixing the two
inverts the acceptance ratio, which still produces fluent text while silently
sampling from the wrong distribution. This repo uses Leviathan's convention
everywhere.) A prime — `p'`, `q'` — denotes a distribution *after* the
temperature/top-k/top-p transform.

### The causal-masking trick

This is the part that makes the algorithm pay. Having drafted `x̃_1..x̃_γ`, we run
the target **once** over the sequence `[last_committed_token, x̃_1, ..., x̃_γ]`.
Because attention is causally masked, position `i` in that sequence can only attend
to positions `≤ i` — so the logits at each position are exactly the distribution
the target *would have produced* had it been fed only the prefix up to that point.
One forward pass therefore yields all γ+1 distributions:

```
p'(·|prefix), p'(·|prefix, x̃_1), ..., p'(·|prefix, x̃_1..γ)
```

That single pass costs about the same as the one pass vanilla decoding would have
spent to produce a *single* token, because at batch 1 it is bandwidth-bound and γ
extra tokens barely move the bandwidth bill. This is the whole point: verification
is nearly free, so anything the draft gets right is pure profit.

### The rejection rule

For `i = 1..γ`, draw `r ~ U(0,1)` and accept `x̃_i` iff

```
r < min(1, p'(x̃_i) / q'(x̃_i))
```

On the first rejection, emit one correction token drawn from the normalised
residual `norm(max(0, p' - q'))` and discard the rest of the draft. If all γ are
accepted, emit a free **bonus token** from the (γ+1)-th target distribution. So an
iteration emits between 1 and γ+1 tokens, and never zero.

Leviathan's Algorithm 1 unifies the correction and bonus cases: it sets
`p'(x) ← p_{n+1}(x)`, replaces it with the residual only when `n < γ`, and then
samples one token from whatever `p'` now is. The correction token and the bonus
token are the *same line of code*.

**Why it is exact.** For a single position, the emitted-token law is

```
P(emit t) = q'(t)·min(1, p'(t)/q'(t))  +  (1-β)·norm(max(0, p'-q'))(t)
          = min(q'(t), p'(t))          +  max(0, p'(t) - q'(t))
          = p'(t)
```

splitting on the sign of `p'-q'`. The residual's normalising constant is exactly
`1-β`, where `β = Σ_x min(p'(x), q'(x))` is the acceptance rate — which is what
makes the second term collapse. `tests/test_sampling.py` asserts this identity
directly, to 1e-6, with no model loaded.

### Greedy falls out

At `temperature=0` the transform makes `p'` and `q'` one-hot. The general rule then
collapses to "accept iff the draft's argmax equals the target's argmax", and the
residual collapses to a one-hot on the target's argmax. So greedy speculative
decoding provably emits the target's greedy sequence — **with no branch in the
decoder**. This repo verifies that it falls out of the general path rather than
special-casing it.

### Theory

With acceptance rate α and cost coefficient `c` (the ratio of one draft forward
pass to one target forward pass — *measured*, not inferred from parameter counts):

```
E[tokens per iteration] = (1 - α^(γ+1)) / (1 - α)              [Leviathan Eq. 1]
speedup                 = (1 - α^(γ+1)) / ((1 - α)·(γc + 1))   [Leviathan Thm 3.8]
```

There is no closed form for the optimal γ; the paper finds it numerically, and so
does `specdec/theory.py`. Improvement requires `α > c` (Corollary 3.9).

**What Eq. 1 agreement is and isn't evidence for.** At γ=1 the formula degenerates
to `1+α`, which also falls out of plain two-outcome arithmetic
(`E = 2α + 1(1-α) = 1+α`). Reproducing it confirms token *accounting* and nothing
about the algorithm's structure, so it is not cited as evidence here. The capped
geometric structure is only a real claim at γ≥2, and is tested at γ∈{3,4,6} where
`E = 1+α+α²+…+α^γ`.

**α is accepted/evaluated, not accepted/proposed.** Def. 3.1 makes β a *per-position
conditional* acceptance probability, so only positions actually put through the
acceptance test belong in the denominator. The loop breaks at the first rejection,
so tokens drafted after it were generated (they cost forward passes) but never
tested. Counting them biases α low — measured bias on the dev pair: 0.000 at γ=1,
rising to 0.258 at γ=6. Feeding the wrong ratio into Eq. 1 predicts 2.52 tokens/iter
at γ=6 against 4.57 measured, and non-monotonically *falls* from γ=4 to γ=6. The
tell is that α should be roughly γ-independent (a property of the pair and the task);
measured α is 0.91/0.87/0.89/0.87 across γ∈{1,2,4,6}, while accepted/proposed slides
0.91→0.62. Both are reported: the wasted-work ratio is `draft_efficiency`, and it is
what makes the speedup curve hump over.

Eq. 1 also assumes per-position acceptance is i.i.d., which real prefixes violate —
acceptance is autocorrelated, because predictable text stays predictable for several
tokens running. So `tests/test_theory.py` synthesises the i.i.d. condition exactly
(a p'/q' pair with known overlap α, resampled per position) rather than reading α
off a language model: under those conditions any deviation is the implementation's
fault, which is what makes it a test. Deviation on *real* models is a finding to
explain, not a failure, and belongs in the benchmark.

---

## Results

**TODO — no benchmark has been run.** Every number below requires a Colab T4 run
that has not happened yet. Nothing here is estimated or reproduced from the papers.

| Result | Status |
| --- | --- |
| Eq. 1 geometric structure, γ∈{3,4,6}, synthetic i.i.d. | ✅ matches within 4×SE (CPU, no timing) |
| Greedy parity gate, 12 prompts × 256 tok, γ∈{1,4} | ✅ 0 divergences (α=0.956 / 0.877) |
| Tier 1 equivalence: first-token vs exact p′, N=180k pooled | ✅ pooled chi-square gate; broken variant p=5e-165; per-seed p-values pass KS-uniform |
| Tier 2 shadow check: cache vs fresh pass, 5 prompts × 256 tok | ✅ softmax diff ~1e-5 vs O(1) for a bug (6460× separation); negative control catches a corrupted prefix |
| Distributional equivalence full write-up | Phase 3 in progress |

### Why equivalence holds over the whole sequence, not just its head

Two results compose into a proof by induction:

1. **Tier 1** establishes that the emitted token at iteration 1 is drawn from
   exactly the target's distribution p′ (the analytic identity in Tier 0, confirmed
   by a pooled chi-square at N=180k, with a strict negative control).
2. **The Tier 2 shadow check** establishes that after *every* iteration the KV cache
   is numerically identical — in probability space, to a pair-calibrated tolerance —
   to one that had only ever seen the committed prefix. It records the target logits
   produced by the incremental, rolled-back cache at *each* committed position and
   compares them, position by position, to a single fresh forward pass over the final
   sequence. A rollback bug diverges by O(1); clean drift is ~1e-5.

   Two details make this a proof rather than a smell test. **The tolerance is
   calibrated per pair, not hardcoded:** it is set to 20× the measured clean
   chunk-order floor (token-by-token vs single-pass, a computation with no rollback
   and so no way for a bug to inflate it). gpt2/fp32 gives τ≈5e-4; Qwen/fp16 on the
   T4 will have a larger floor and τ scales with it, so a gate that passes on the Mac
   cannot silently mask an fp16-sized bug on Colab. **The check is per-position and
   localising:** the negative control injects a fault at a known rejection boundary
   and confirms every position *before* it stays clean (6.7e-6) while the position
   right after breaks by O(1) (9.4e-2) — which is exactly the per-position statement
   the induction needs, not merely "something, somewhere, diverged."

Given (2), the prefix entering every iteration is indistinguishable from a clean
one, so **every iteration is iteration 1 from a fresh prefix**, and (1) applies to it.
By induction the emission at every position is exactly p′. That is a proof over the
whole sequence — stronger than a statistical bound on the joint distribution of the
first few tokens, which at realistic N is two saturated numbers being compared.
| Benchmark prompt sets (4 domains × 50), provenance + length-matched | ✅ built; contamination-aware sources, medians 19.5–23 tok |
| Contamination probe (per-domain surprisal) | tool + Mac methodology ✅; Qwen numbers via Colab `--stage surprisal` |
| Headline theory-vs-measured speedup plot | TODO — Phase 6 |
| Gamma sweep | TODO — Phase 5 |
| Batched ragged-acceptance decoder + per-row shadow gate | ✅ built & gated (greedy==single-row, no cross-row leakage); curve on Colab |
| Measured α per domain | TODO — Phase 5 |
| Measured c | TODO — Phase 4 (harness) |

---

## Hardware and reproduction

Two machines, and the split is deliberate.

| | Dev / correctness | Benchmark |
| --- | --- | --- |
| Machine | Apple M1 MacBook Air, 8GB | Google Colab free tier |
| Accelerator | none used (CPU only) | NVIDIA T4 16GB |
| Models | `distilgpt2` + `gpt2` (fp32) | `Qwen2.5-0.5B` + `Qwen2.5-3B` (fp16) |
| Produces | correctness results | **every timing number** |

**What runs where, as policy — not rediscovered per task.** The 8GB Mac is a daily
driver (browsers resident); free RAM routinely sits near 60MB and volume generation
swap-thrashes, inflating a 6-minute job to 2 hours. So:

- **Mac** runs everything *exact and deterministic*: Tier 0 analytic identities,
  all unit tests, the ScriptedDraft rollback coverage, and the Tier 2 shadow check.
  These need one or a handful of forward passes, not volume, and they give a
  yes/no answer with no sampling.
- **Colab (T4)** runs everything that needs *volume generation*: the benchmark
  sweep (the only source of timing numbers), the hazard/dispersion study at ~200
  prompts, and any Monte Carlo that wants many thousands of sequences. Distribution
  studies use fp32 on the T4 too — trivially small — so their numerics stay
  comparable to the Mac rather than introducing an fp16 confound.

The rule of thumb: if a check's cost is dominated by *how many tokens it generates*,
it belongs on Colab; if by *how carefully it inspects one run*, it belongs on the Mac.

**Running jobs on the 8GB machine — a hard rule.** Never run two memory-heavy jobs
at once (a test suite plus a measurement will both swap and each take many times
longer), and use **at most one background waiter, ever** — never a second waiter for
a job that already has one. A blocking foreground run with a timeout is preferred to
a background job plus a poller. Redundant waiters are pure memory waste on a box that
is already near its limit.

The M1 Air is fanless and thermally throttles under sustained load, so **no latency
number from it may enter this README**. That is enforced in code, not by
discipline: `specdec/device.py` tags any non-CUDA run `"publishable": false` and
prints a loud banner. The test suite runs on CPU and never touches MPS — MPS fp16
has accumulation quirks that would make the chi-square test flake, and debugging a
non-bug is the most expensive kind of debugging.

```bash
make venv && make install-mac   # python3.12 venv + pinned deps
make test                       # correctness suite, CPU, ~5 min budget
make test-fast                  # analytic tests only, no weights needed
```

Dependencies are split: `requirements-base.txt` pins everything except torch and
installs identically on both machines; `requirements-mac.txt` adds the local torch
wheel. Colab uses its runtime's preinstalled torch — reproducibility there comes
from pinning the *runtime image*, with the resolved torch version recorded into
every results JSON rather than pinned.

### Benchmark machine: verified environment

Every fact below was printed by a cell on the actual runtime, not assumed.

| | |
| --- | --- |
| Colab runtime tag | `release-colab-external-images_20260715-060047_RC00` |
| GPU | NVIDIA T4 (Turing, SM 7.5) |
| torch | `2.11.0+cu128`, CUDA 12.8 — **unchanged by our install** |
| python | 3.12.13 |
| transformers preinstalled | **5.13.1** |
| transformers pinned by us | **4.57.6** |
| huggingface-hub after install | 0.36.2 |

**The pin is a two-major-version downgrade per session, not a no-op.** Colab ships
transformers 5.13.1; we install 4.57.6, whose cache API (`DynamicCache.crop`) this
project depends on. Verified on the T4: `crop` truncates 12→8 and the
crop-then-replay logits are **bit-identical** to a cache that never saw the
rejected tokens (`max_abs_diff = 0.0`). torch is untouched: `2.11.0+cu128` before
and after.

Installing 4.57.6 downgrades `huggingface-hub` to **0.36.2** and breaks `gradio`.
The gradio breakage is harmless — nothing in this repo imports it. The hub
downgrade is a convergence rather than a cost: 0.36.2 is exactly what the Mac
resolved, so both machines agree on it.

**The bootstrap must restart the runtime after installing.** A notebook keeps the
already-imported module in `sys.modules`, so a later `import transformers` silently
returns 5.13.1 even though 4.57.6 is on disk. The validation cell only passed
because it ran the check in a *fresh subprocess*. The real bootstrap therefore
installs, restarts, and then **asserts** `transformers.__version__ == "4.57.6"`
before any model loads — a hard failure, not a warning.

**Qwen2 GQA cache rollback: verified on the T4.** gpt2 is MHA, so the earlier
gpt2 result said nothing about Qwen2's grouped-query cache, whose head dimension
differs. Measured on the benchmark pair, fp16:

| | draft (0.5B) | target (3B) |
| --- | --- | --- |
| heads | 14 attn / 2 kv (GQA 1:7) | 16 attn / 2 kv (GQA 1:8) |
| head_dim | 64 | 128 |
| KV cache shape | `[1, 2, 12, 64]` | `[1, 2, 12, 128]` |
| crop 12→8, `max|diff|` | 0.0, bit-identical | 0.0, bit-identical |

sdpa on both, tokenizers identical, peak VRAM 6.78 / 14.56 GB, capability (7,5)
Turing so FA2 correctly excluded.

**Vocabulary padding is masked.** Qwen2.5 has `len(tokenizer) = 151665` but
`config.vocab_size = 151936` — **271 untrained rows that decode to no token** and
still carry logits. The residual `norm(max(0, p'-q'))` spans the whole vector and
the two models' untrained rows are independently arbitrary, so a rejection can emit
an undecodable id. An all-zero embedding row gives logit `0.0`, which out-ranks
every rare-but-real token with a negative logit — this is not a tail event.

`mask_id_floor = len(tokenizer)` is derived at load, asserted equal across draft
and target, applied inside `sampling.py` **before** the transform, and recorded in
every results JSON. *Identically* is load-bearing: masking one side changes p'
relative to q' and corrupts the acceptance ratio (`test_asymmetric_masking_breaks_the_acceptance_ratio`).

Nothing in the suite could have caught this before. Greedy parity: argmax never
lands there. Tier 1: compares against exact `p'`, which itself contains the garbage
support — self-consistent, passes. Baseline-vs-spec: both sample the same padded
distribution. And the dev pair is structurally blind — gpt2 has 50257 = 50257, zero
padding. The clean dev result *was* the blind spot.

**Attention implementation is pinned, not defaulted.** `attn_implementation="sdpa"`
is requested in the config, asserted after load, and recorded in every results
JSON. eager vs sdpa materially changes tokens/sec, and transformers picks the
default from what happens to be installed — so an unrecorded default can shift
between two runs of the "same" benchmark. `flash_attention_2` is rejected outright:
the T4 is Turing and FA2 needs Ampere or newer.

---

## Repo layout

```
specdec/
  device.py       device/dtype resolution, sync(), publishability interlock
  sampling.py     the transform + accept/reject/residual as PURE functions
  cache.py        KV cache wrapper: crop/rollback + the invariant assertion
  models.py       loading + the tokenizer-compatibility assertion
  baseline.py     vanilla autoregressive decoding, explicit KV cache
  speculative.py  the core algorithm                        [Phase 2]
  metrics.py      acceptance rate, accepted length, latency [Phase 4]
  theory.py       closed-form expected tokens + speedup     [Phase 6]
configs/          model pairs as YAML; nothing hardcoded
tests/            correctness suite
results/          committed raw JSON + generated PNGs
```

Two design choices worth naming:

**`sampling.py` is pure.** The transform, the acceptance ratio, and the residual
are functions of probability vectors with no model, cache, or global state
attached. This is what lets the correctness suite check the algebra in closed form
with no weights loaded, and run 20k Monte Carlo trials against cached logits
without a forward pass per trial. Burying these inside the decoding loop would make
those tests impossible.

**The cache invariant is `cache_len == seq_len - 1`.** Asserted at the top of every
iteration under `--strict`. The baseline primes on `prompt[:-1]` and then feeds one
token per step specifically so this invariant holds uniformly and carries over
unchanged to speculative decoding, where the target is fed
`[last_committed_token, x̃_1..x̃_γ]`.

---

## Limitations

**TODO** — to be written honestly once there are results to be honest about.

---

## References

- Leviathan, Kalman & Matias (2023). *Fast Inference from Transformers via
  Speculative Decoding*. ICML 2023. arXiv:2211.17192.
- Chen, Borgeaud, Irving, Lespiau, Sifre & Jumper (2023). *Accelerating Large
  Language Model Decoding with Speculative Sampling*. arXiv:2302.01318.
