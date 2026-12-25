# Speculative Decoding

A from-scratch implementation of speculative decoding. The decoding loop is written
directly against an explicit KV cache. It doesn't use
`model.generate(assistant_model=...)` or any other library version.

**Status:** Phases 0 to 3 are done on the correctness side. The analytic and Monte Carlo
tests (Tier 0 and 1) and the shadow check (Tier 2) all pass on the Mac. The benchmark has
not been run yet, so there are no performance numbers here. Each `TODO` below is a run
that is still pending.

## The algorithm

At batch size 1, autoregressive decoding is limited by memory bandwidth. Generating one
token means reading every model parameter from memory, so the time per token is roughly
model size divided by bandwidth, and most of the compute sits idle.

Speculative decoding uses that idle compute. A small **draft** model proposes γ tokens.
The large **target** model checks all of them in one forward pass, and a rejection
sampling rule decides how many to keep. The output distribution is exactly the target
model's.

**Notation.** I follow Leviathan et al.: `p` is the target and `q` is the draft. Chen et
al. use the opposite. Mixing the two inverts the acceptance ratio, and the output still
looks fluent even though it is sampled from the wrong distribution. A prime (`p'`, `q'`)
means the distribution after the temperature/top-k/top-p transform.

### Checking γ tokens in one pass

After drafting `x̃_1..x̃_γ`, the target runs once over
`[last_committed_token, x̃_1, ..., x̃_γ]`. Attention is causally masked, so position `i`
only sees positions `≤ i`. The logits at each position are therefore the same as if the
target had been given only the prefix up to that point. One forward pass gives all γ+1
distributions:

```
p'(·|prefix), p'(·|prefix, x̃_1), ..., p'(·|prefix, x̃_1..γ)
```

This pass costs about the same as the pass that normal decoding uses for a single token,
because at batch 1 the time goes into reading the weights and γ extra tokens barely change
that.

### The rejection rule

For `i = 1..γ`, draw `r ~ U(0,1)` and accept `x̃_i` iff

```
r < min(1, p'(x̃_i) / q'(x̃_i))
```

On the first rejection, sample one correction token from the normalised residual
`norm(max(0, p' - q'))` and discard the rest of the draft. If all γ are accepted, sample a
**bonus token** from the (γ+1)-th target distribution. Each iteration emits between 1 and
γ+1 tokens.

Leviathan's Algorithm 1 handles both cases in one step. It sets `p'(x) ← p_{n+1}(x)`,
replaces it with the residual only when `n < γ`, and then samples one token from `p'`. The
correction token and the bonus token come from the same line of code.

**Why it is exact.** For a single position, the probability of emitting token t is

```
P(emit t) = q'(t)·min(1, p'(t)/q'(t))  +  (1-β)·norm(max(0, p'-q'))(t)
          = min(q'(t), p'(t))          +  max(0, p'(t) - q'(t))
          = p'(t)
```

The last step splits on the sign of `p'-q'`. The second term simplifies because the
normalising constant of the residual is exactly `1-β`, where `β = Σ_x min(p'(x), q'(x))`
is the acceptance rate. `tests/test_sampling.py` checks this identity directly, to 1e-6,
without loading a model.

### Greedy decoding

At `temperature=0` the transform makes `p'` and `q'` one-hot. The rule becomes "accept iff
the draft's argmax equals the target's argmax", and the residual becomes a one-hot on the
target's argmax. So greedy speculative decoding emits the target's greedy sequence, and
the decoder needs no separate branch for it. The tests check this on the general code path.

### Theory

With acceptance rate α and cost coefficient `c` (the time of one draft forward pass
divided by one target forward pass, measured and not estimated from parameter counts):

```
E[tokens per iteration] = (1 - α^(γ+1)) / (1 - α)              [Leviathan Eq. 1]
speedup                 = (1 - α^(γ+1)) / ((1 - α)·(γc + 1))   [Leviathan Thm 3.8]
```

There is no closed form for the best γ. The paper finds it numerically, and so does
`specdec/theory.py`. A speedup needs `α > c` (Corollary 3.9).

**Testing Eq. 1.** At γ=1 the formula reduces to `1+α`, which also follows from simple
two-outcome arithmetic (`E = 2α + 1(1-α) = 1+α`). Matching it only shows that tokens are
counted correctly. The capped geometric form can only be tested at γ≥2, so the tests use
γ∈{3,4,6}, where `E = 1+α+α²+…+α^γ`.

**α is accepted/evaluated, not accepted/proposed.** Def. 3.1 defines β as a conditional
probability per position, so the denominator should only count positions that went through
the acceptance test. The loop stops at the first rejection, so tokens drafted after it were
generated but never tested. Counting them makes α too low. On the dev pair this bias is
0.000 at γ=1 and rises to 0.258 at γ=6. With the wrong ratio, Eq. 1 predicts 2.52
tokens/iter at γ=6 against 4.57 measured, and the prediction falls from γ=4 to γ=6.

α depends on the model pair and the task, so it should stay roughly the same as γ changes.
Measured α is 0.91/0.87/0.89/0.87 across γ∈{1,2,4,6}, while accepted/proposed drops from
0.91 to 0.62. Both are reported. The second one is called `draft_efficiency`, and the
wasted work it measures is why the speedup curve goes up and then comes down.

Eq. 1 also assumes that acceptance is i.i.d. across positions. Real text breaks this,
because predictable text tends to stay predictable for several tokens. So
`tests/test_theory.py` builds the i.i.d. case directly (a p'/q' pair with a known overlap
α, resampled per position). There, any deviation is a bug in the implementation. On real
models a deviation is expected, and it will be reported in the benchmark.

## Results

**TODO:** the benchmark has not been run. It needs a Colab T4. Nothing here is estimated
or copied from the papers.

| Result | Status |
| --- | --- |
| Eq. 1 geometric structure, γ∈{3,4,6}, synthetic i.i.d. | Done. Matches within 4×SE (CPU, no timing) |
| Greedy parity, 12 prompts × 256 tok, γ∈{1,4} | Done. 0 divergences (α=0.956 / 0.877) |
| Tier 1 equivalence: first token vs exact p′, N=180k pooled | Done. Pooled chi-square test passes; a deliberately broken variant gives p=5e-165; per-seed p-values pass a KS test for uniformity |
| Tier 2 shadow check: cache vs fresh pass, 5 prompts × 256 tok | Done. Softmax diff ~1e-5 vs O(1) for a bug (6460× separation); the negative control catches a corrupted prefix |
| Distributional equivalence, full write-up | In progress (Phase 3) |
| Benchmark prompt sets (4 domains × 50), sources recorded, similar lengths | Done. Medians 19.5–23 tokens |
| Contamination probe (surprisal per domain) | Tool and method done on the Mac; Qwen numbers come from Colab with `--stage surprisal` |
| Batched decoder with uneven acceptance, and a shadow check per row | Done. Greedy matches single-row decoding and nothing leaks across rows; the batch-size curve needs Colab |
| Measured c | TODO (Phase 4 harness) |
| Measured α per domain | TODO (Phase 5) |
| Gamma sweep | TODO (Phase 5) |
| Theory vs measured speedup plot | TODO (Phase 6) |

### Why equivalence holds for the whole sequence

The argument is an induction with two parts.

1. **Tier 1** shows that the token emitted at iteration 1 is drawn from exactly the
   target's distribution p′. Tier 0 proves the identity, and a pooled chi-square test at
   N=180k confirms it, with a strict negative control.
2. **The Tier 2 shadow check** shows that after every iteration the KV cache matches one
   that has only seen the committed prefix, within a tolerance in probability space. It
   records the target logits from the incremental, rolled-back cache at each committed
   position and compares them with a single fresh forward pass over the final sequence. A
   rollback bug diverges by O(1), while normal drift is ~1e-5.

By (2), the prefix entering each iteration is as good as a clean one, so (1) applies to
every iteration. By induction, the emission at every position is exactly p′. This is
stronger than a statistical test on the joint distribution of the first few tokens, which
has very little power at a realistic N.

Two details of the shadow check:

- **The tolerance is measured for each model pair.** It is 20× the difference between
  token-by-token and single-pass forward runs on the same text. That comparison has no
  rollback, so a rollback bug can't inflate it. gpt2 in fp32 gives τ≈5e-4. Qwen in fp16 has
  more numerical noise, so τ is larger there. A fixed value tuned on the Mac wouldn't be
  valid on Colab.
- **It works per position.** The negative control injects a fault at a known rejection
  boundary. Every position before it stays clean (6.7e-6), and the position right after it
  breaks by O(1) (9.4e-2). The induction needs this per-position result.

## Hardware and reproduction

| | Dev / correctness | Benchmark |
| --- | --- | --- |
| Machine | Apple M1 MacBook Air, 8GB | Google Colab free tier |
| Accelerator | none used (CPU only) | NVIDIA T4 16GB |
| Models | `distilgpt2` + `gpt2` (fp32) | `Qwen2.5-0.5B` + `Qwen2.5-3B` (fp16) |
| Produces | correctness results | all timing numbers |

The 8GB Mac usually has around 60MB of free RAM with a browser open. Long generation jobs
swap heavily there, and a 6-minute job can take 2 hours. So the work is split like this:

- **Mac:** everything exact and deterministic. That is the Tier 0 identities, all unit
  tests, the ScriptedDraft rollback coverage and the Tier 2 shadow check. These need only a
  few forward passes.
- **Colab (T4):** everything that generates a lot of text. That is the benchmark sweep (the
  only source of timing numbers), the hazard/dispersion study at ~200 prompts, and any Monte
  Carlo test that needs thousands of sequences. Distribution studies use fp32 on the T4 too,
  so their numerics stay comparable with the Mac.

On the 8GB machine, run only one memory-heavy job at a time. Two of them will both swap and
take many times longer. Prefer a foreground run with a timeout over a background job with
something polling it.

The M1 Air has no fan and throttles under sustained load, so no latency number from it goes
into this README. The code enforces this: `specdec/device.py` tags every non-CUDA run with
`"publishable": false` and prints a warning. The test suite runs on CPU and never uses MPS,
because fp16 accumulation on MPS would make the chi-square test flaky.

```bash
make venv && make install-mac   # python3.12 venv + pinned deps
make test                       # correctness suite, CPU, ~5 min budget
make test-fast                  # analytic tests only, no weights needed
```

`requirements-base.txt` pins everything except torch and installs the same way on both
machines. `requirements-mac.txt` adds the local torch wheel. Colab uses the torch that comes
with its runtime. There, reproducibility comes from pinning the runtime image, and the torch
version is saved in every results JSON.

### Benchmark environment

These values were printed on the Colab runtime itself.

| | |
| --- | --- |
| Colab runtime tag | `release-colab-external-images_20260715-060047_RC00` |
| GPU | NVIDIA T4 (Turing, SM 7.5) |
| torch | `2.11.0+cu128`, CUDA 12.8 (not changed by our install) |
| python | 3.12.13 |
| transformers preinstalled | 5.13.1 |
| transformers pinned by us | 4.57.6 |
| huggingface-hub after install | 0.36.2 |

**transformers is downgraded by two major versions in every session.** Colab ships
5.13.1. This project needs 4.57.6 for its cache API (`DynamicCache.crop`). On the T4, `crop`
truncates 12→8, and the logits after crop and replay are bit-identical to a cache that never
saw the rejected tokens (`max_abs_diff = 0.0`).

Installing 4.57.6 also moves `huggingface-hub` to 0.36.2, which is the version the Mac uses,
and breaks `gradio`, which this repo doesn't import.

**Restart the runtime after installing.** The notebook keeps the already imported module in
`sys.modules`, so without a restart `import transformers` still returns 5.13.1. The bootstrap
installs, restarts, and then asserts `transformers.__version__ == "4.57.6"` before any model
loads.

**Qwen2 cache rollback on the T4.** gpt2 uses ordinary multi-head attention, so testing it
says nothing about Qwen2's grouped-query cache. Measured on the benchmark pair in fp16:

| | draft (0.5B) | target (3B) |
| --- | --- | --- |
| heads | 14 attn / 2 kv (GQA 1:7) | 16 attn / 2 kv (GQA 1:8) |
| head_dim | 64 | 128 |
| KV cache shape | `[1, 2, 12, 64]` | `[1, 2, 12, 128]` |
| crop 12→8, `max|diff|` | 0.0, bit-identical | 0.0, bit-identical |

Both models use sdpa, the tokenizers are identical, and peak VRAM is 6.78 / 14.56 GB. The GPU
capability is (7,5), Turing, so FA2 is excluded.

**Vocabulary padding is masked.** Qwen2.5 has `len(tokenizer) = 151665` but
`config.vocab_size = 151936`. The 271 extra rows are untrained and don't decode to any token,
but they still have logits. The residual `norm(max(0, p'-q'))` covers the whole vector, so a
rejection could emit an id that can't be decoded. An all-zero embedding row gives logit `0.0`,
which is higher than any real token with a negative logit, so this is not rare.

`mask_id_floor = len(tokenizer)` is computed at load, checked to be equal for draft and
target, applied in `sampling.py` before the transform, and saved in every results JSON. It has
to be the same for both models. Masking only one changes p' relative to q' and breaks the
acceptance ratio (`test_asymmetric_masking_breaks_the_acceptance_ratio`).

The other tests couldn't catch this. In greedy parity the argmax never lands on those rows.
Tier 1 compares against the exact `p'`, which contains the same extra rows. Baseline and
speculative decoding both sample from the same padded distribution. And the dev pair has no
padding at all (gpt2 has 50257 = 50257).

**The attention implementation is pinned.** `attn_implementation="sdpa"` is set in the config,
checked after load and saved in every results JSON. eager and sdpa run at different speeds, and
the transformers default depends on what is installed, so two runs of the same benchmark could
differ. `flash_attention_2` is rejected because the T4 is Turing and FA2 needs Ampere or newer.

## Repo layout

```
specdec/
  device.py       device/dtype resolution, sync(), the publishable flag
  sampling.py     the transform and accept/reject/residual as pure functions
  cache.py        KV cache wrapper: crop/rollback and the length check
  models.py       loading and the tokenizer compatibility check
  baseline.py     vanilla autoregressive decoding, explicit KV cache
  speculative.py  the core algorithm
  metrics.py      acceptance rate, accepted length, latency
  theory.py       closed-form expected tokens and speedup
configs/          model pairs as YAML
tests/            correctness suite
results/          raw JSON and generated PNGs
```

**`sampling.py` has only pure functions.** The transform, the acceptance ratio and the residual
work on probability vectors, with no model, cache or global state. So the tests can check the
algebra without loading weights, and can run 20k Monte Carlo trials on cached logits without a
forward pass per trial.

**The cache always satisfies `cache_len == seq_len - 1`.** With `--strict` this is asserted at
the start of every iteration. The baseline primes on `prompt[:-1]` and then feeds one token per
step, so the same rule holds for it and for speculative decoding, where the target is fed
`[last_committed_token, x̃_1..x̃_γ]`.

## Limitations

**TODO:** to be written once there are results.

## References

- Leviathan, Kalman & Matias (2023). *Fast Inference from Transformers via
  Speculative Decoding*. ICML 2023. arXiv:2211.17192.
- Chen, Borgeaud, Irving, Lespiau, Sifre & Jumper (2023). *Accelerating Large
  Language Model Decoding with Speculative Sampling*. arXiv:2302.01318.
