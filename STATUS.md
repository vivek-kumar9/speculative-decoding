# STATUS — durable checkpoint

_Last updated: 2026-07-20. This is a recovery document, not a progress summary. If
context is lost, read this top-to-bottom before touching anything. Every claim here is
meant to be re-verifiable against the cited file / commit / results JSON._

Project: research-grade, end-to-end **speculative decoding** (Leviathan et al. 2023,
arXiv:2211.17192; Chen et al. 2023, arXiv:2302.01318) as an ML-systems portfolio piece.
Correctness gates speed. Every README number must trace to a committed raw JSON under
`results/`. No `model.generate(assistant_model=...)` for the core.

Hardware split (deliberate, load-bearing):
- **Dev machine** = M1 MacBook Air 8 GB, fanless, CPU/MPS, **no CUDA**. Runs all
  correctness. **No latency number from here may ever enter the README.**
- **Benchmark machine** = Colab free **T4 16 GB**. **Every** timing number comes from
  here. `specdec/device.py` owns all `torch.cuda.*`/`torch.mps.*`; non-CUDA runs are
  stamped `"publishable": false` with a loud banner.

Pair: draft `Qwen/Qwen2.5-0.5B-Instruct`, target `Qwen/Qwen2.5-3B-Instruct`, fp16, sdpa
(T4 is Turing SM 7.5 — no FlashAttention-2). Config: `configs/bench-t4.yaml`.
Dev/correctness pair is gpt2-family on CPU.

---

## Phase / gate status

| Phase / gate | State | Evidence |
|---|---|---|
| P0–P2 scaffold, device abstraction, seeding | done | committed |
| P3 distributional-equivalence gate (Tier 0 algebra / Tier 1 Monte-Carlo / Tier 2 shadow) | done | `tests/test_sampling.py`, `specdec/shadow.py`, commits c84911a → b2b2c61 |
| P4 contamination probe + held-out prompt sets | done | `specdec/surprisal.py`, `benchmarks/prompts/`, commits 36fbdb1, fe8f366, d039a64, 7447e58 |
| P5 timing harness (provenance, c, chat-template ablation, sweep, batch ablation) | code done | `benchmarks/run_bench.py`, `specdec/metrics.py`, commits 9f70fb7, 416771d |
| **Colab Cell A** — Qwen fp16 cache correctness (single + batched shadow) | **PASSED** | τ=0.192 live-calibrated; localise True/True |
| **Colab Cell B** — chat-template common-mode ablation | **PASSED** | verdict: common-mode (spread small; cross-domain alpha licensed) |
| **Colab Cell C** — contamination probe on real Qwen | **PASSED** | **chat vs-matched-unseen delta = −1.15, FLAGGED** (well below same-domain unseen → memorisation signal); other domains clean |
| **Colab Cell D** — the sweep (`run_bench.py --config bench-t4`) | **fixes IMPLEMENTED; not yet re-run** | star grid + decode-regime c(B) + instrumentation; see below |
| P6 theory-vs-measured speedup plot | not started | needs Cell D + a correct `c` |
| README results tables | TODO placeholders | awaiting Cell D numbers |

Cells A/B/C ran on the **real Qwen fp16 target on the T4** and passed. Qwen weights are
cached on the Colab instance. Cell C's chat memorisation flag (−1.15) is a real finding
to carry into the write-up: the chat prompt set (OASST1, pre-release) shows gross
memorisation vs its same-domain post-release anchor; prose/code/math did not flag.

---

## Cell D (the sweep): both fixes IMPLEMENTED — ready for one clean re-run

Both blockers diagnosed in the prior session are now fixed in code (verified on Mac
smoke; committed). Cell D has NOT been re-run yet — that is the next action, on a fresh T4.

**Fix 1 — `c` was measured in the wrong regime; now decode-regime + `c(B)`.**
Root cause (confirmed): `measure_cost_ratio` measured a **prefill over the whole
calibration prompt, `use_cache=False`, batch 1** — the most launch-overhead-dominated
corner — so `c=0.71` reflected per-forward launch/dispatch overhead, not the ~0.17 FLOP
ratio. That is NOT what the Leviathan speedup formula's `c` denotes.
- `specdec/metrics.py::measure_cost_ratio` **rewritten**: times a **cached single-token
  decode forward** (`use_cache=True`, one new token) on a **KV cache primed to 64
  tokens** (rolled back with `KVCache.crop` after each step, so every repeat times a step
  at the same realistic mid-generation length — not the cheapest length-0 step). Takes
  `prime_len` (default 64) and `batch_size`; records `regime`, `prime_len`, `batch_size`.
- **`c(B)`**: `run_bench.py::run_batch_ablation` now measures `c` at **each batch size**
  and stores it as `c_at_batch` in every `B{n}` row, printed inline. Interpretation the
  output supports: if `c(B)` falls toward ~0.17 as B grows, the B=1 value was launch-bound
  and the batched speedup story must be read against `c(B)` — that decay IS the finding.
- The headline `result["c"]` stays (B=1) but is **labelled the launch-bound-regime value**;
  the HIGH-`c` banner now points to `c(B)` instead of "check the pair".
- Locked by `tests/test_metrics.py::test_measure_cost_ratio_decode_regime_primed_cache`
  (gpt2): asserts positive ratio, records `prime_len`/`batch_size`, and — the priming
  correctness check — a clean return proves the cache held ≥`prime_len` (else `crop`
  raises). NOT an algorithm change; measurement only.

**Fix 2 — grid right-sized to a star ablation (18 configs), full grid behind `--full`.**
The 84+6=90-config cross-product was ~15–38 h. `run_bench.py::build_sweep` now defaults to
a **star ablation** about anchor **(prose, γ=4, T=1.0)**: γ-curve {1,2,3,4,5,6,8} (7) +
domains {prose,code,math,chat} at γ4/T1 (+3) + temps {0,0.7,1.0} at prose/γ4 (+2), deduped
= **12 sweep configs**, + 6 batch = **18**. `--full` restores the exact 84-config
cross-product at repeats=20/max_new=128.
- **Timing knobs:** default `STAR_REPEATS=12`, `STAR_MAX_NEW=96`, **`n_prompts=12` kept**
  (per-domain α is a headline result; its CI must not widen). CLI overrides `--repeats`
  and `--max-new` added for tuning to the T4's contention.
- **Wall-clock (calibrated to the observed 166 s/prompt at 12/20/128 → t_fwd≈32 ms
  contended, ≈22 ms fresh):** at the default 12/96 the star is **~2.5 h fresh / ~3.7 h
  contended — OVER the ~2 h target.** **`repeats` is α-neutral** (α is measured once per
  prompt OUTSIDE the timing loop in `run_config`), so it is the safe lever:
  | knobs | α | fresh T4 | contended T4 |
  |---|---|---|---|
  | 12/96 (default) | unchanged | ~2.5 h | ~3.7 h |
  | **8/96 (recommended launch)** | unchanged | **~2.0 h** | ~2.8 h |
  | 6/96 | unchanged | ~1.7 h | ~2.4 h |
  | 8/64 | α thinner | ~1.4 h | ~1.9 h |
  Do NOT cut `max_new` to save time — it thins per-prompt α. Cut `repeats`.
- **Recommended launch:** `python benchmarks/run_bench.py --config bench-t4 --repeats 8`.
  The run **checkpoints every config and supports `--resume`**, and the instrumentation
  prints each config's wall-time — so after config 1 you know the real per-config cost on
  that T4 and can Ctrl-C + relaunch `--repeats 6 --resume` if it is contended. A blown
  session is never wasted.

**Instrumentation (kept):** `run_bench.py` prints (all `flush=True` — Colab block-buffers
long cells): `[c] ... draft=..ms target=..ms`, `[chat-template] ... verdict`, the sweep
size up front, `[idx/total] KEY START/DONE in Ns` per config, a per-prompt heartbeat,
`[batch] ...` bracket, and per-B `c(B=n)=..` lines. A long run is now legible, not a stall.

---

## Load-bearing invariants — MUST NEVER REGRESS

Each is a bug that was found the hard way and is now pinned by a test. Breaking any of
these silently corrupts correctness or produces an unpublishable/ wrong number.

1. **τ is pair-calibrated live, never hardcoded — fp16 vs fp32 matters.**
   `specdec/shadow.py`: `TAU_MULTIPLE = 20.0`; `calibrate_tau` measures the live clean
   chunk-order floor on the loaded target every run and sets `tau = 20 × floor`
   (`shadow.py:34`, `:67`, `:91`). fp16 clean drift (~1e-3) is ~1000× fp32 — a τ tuned on
   the gpt2/CPU fp32 gate is NOT valid for the Qwen fp16 target. τ, floor, device, dtype
   are recorded into the shadow provenance dict. On the T4 Qwen fp16 run τ resolved to
   0.192 live. **Never replace the live floor with a constant.**

2. **Vocab-mask floor is `len(tokenizer.get_vocab())`, which is ABOVE EOS.**
   `specdec/models.py:181–184`: the floor INCLUDES added special tokens (e.g. Qwen's
   `<|im_end|>` = EOS), unlike `tokenizer.vocab_size` which excludes them. Qwen2.5:
   vocab_size 151643, eos 151645, specials to 151656, `len(get_vocab)` 151665, embedding
   padded to 151936. Masking at `vocab_size` would **mask EOS** and/or leave untrained
   padding rows in the support — the residual `norm(max(0, p'−q'))` can then put mass on
   an id that decodes to nothing. Mask is applied **identically to draft and target**,
   FIRST in `apply_sampling_transform` (`specdec/sampling.py:121`), before temp/top-k/top-p.

3. **The RNG generator must be created on the tensors' device, carrying the index.**
   `specdec/seeding.py::make_generator(seed, device)` creates the Generator on the model's
   device. `specdec/models.py` sets `pair.device = next(target.parameters()).device` so it
   carries the index (`cuda:0`, not bare `cuda`). Guard
   `specdec/sampling.py::_assert_generator_device` compares device **type**, with **index
   required only when both sides carry one** (so `cuda` vs `cuda:0` passes; `cuda:0` vs
   `cuda:1` and any CPU-vs-CUDA fail). Do NOT "fix" a mismatch by moving `probs` to the
   generator's device — that silently samples off-device. Regression-tested on MPS
   (`mps` vs `mps:0` pass, `mps` vs `cpu` fail). Commits cf22841, a05dd51.

4. **At most ONE background waiter, ever.** Prefer a blocking foreground run on the
   memory-constrained Mac; never spawn a second waiter on the same job; never
   `expand(n, vocab)` (materialising an (n, V) tensor swaps for minutes on 8 GB — use
   `sample_many` with `replacement=True`).

Related but also load-bearing: **α = accepted / EVALUATED** (per-position conditional,
Leviathan Def 3.1), not accepted/proposed. Cache invariant `cache_len == seq_len − 1`
asserted exactly (`expect_lag`), rollback via `DynamicCache.crop()`. The single sampling
transform is applied to BOTH draft and target before the accept test — never raw-p vs
filtered-q.

5. **`c` is the DECODE-step cost ratio, primed to a realistic cache length — never a
   prefill.** `specdec/metrics.py::measure_cost_ratio` times a cached single-token forward
   (`use_cache=True`) on a KV cache **primed to `prime_len`=64 tokens** (per-forward cost
   grows with cache length; length 0 measures the cheapest step, not a real one). This is
   what the speedup formula's `c` means. Measuring a prefill/`use_cache=False`/B=1 forward
   lands in the launch-bound corner and inflates `c` toward 1 (that was the `c=0.71`
   artifact). Report **`c(B)`** per batch size, not one scalar. Locked by
   `test_measure_cost_ratio_decode_regime_primed_cache`.

6. **`repeats` is α-neutral; `max_new` is not.** In `run_bench.py::run_config`, α is
   measured **once per prompt, outside the timing repeat loop**. So the safe lever for
   fitting a free-tier session is `--repeats` (leaves every α CI identical); trimming
   `max_new` reduces the accept/reject decisions per prompt and DOES thin α. `n_prompts`
   stays 12 for the same reason (per-domain α is a headline result).

---

## Key commits (newest first)

- _(this session, HEAD)_ Decode-regime `c` + `c(B)`; star-ablation grid + `--full`/`--repeats`; keep instrumentation
- `172da24` Reconcile surprisal stage keys with probe_all; schema test (fixed Cell C KeyError)
- `a05dd51` Loosen generator-device guard to cuda vs cuda:0; pair.device carries the index (Cell B fix)
- `cf22841` Fix generator device mismatch at the source; guard + regression lock (Cell A fix)
- `416771d` Instrument the cache-gather cost; padding-independence check; c with IQR
- `9f70fb7` Batched ragged-acceptance decoder + per-row shadow gate; batch ablation; ordered Colab cells
- `7447e58` Register-match the prose probe (fix false-negative); Phase 5 timing loop
- `d039a64` Fix probe blind spot (same-domain anchor); split suite by axis; Phase 5 scaffold
- `fe8f366` / `36fbdb1` Phase 4: contamination probe, held-out sets, length-matched prompt sourcing
- `b2b2c61` / `85a9d4e` / `6ae9702` Shadow check: live pair-calibrated τ, per-position localisation, EOS-mask guard, one-waiter rule
- `c84911a` Phase 3: distributional-equivalence gate (Tier 0/1 green; Tier 2 ready)

Base before this session = `172da24`, branch `main`. The decode-`c`/star-grid change was
committed this session (see `git log`); it touches `specdec/metrics.py`,
`benchmarks/run_bench.py`, `tests/test_metrics.py`, and this file.

---

## Working-tree state right now

- Clean after the decode-`c`/star-grid commit. No `push` has been requested — the change
  is committed locally only. Re-running Cell D pulls from the repo, so **push before the
  Colab re-run** (the user will say when).
- Files changed this session: `specdec/metrics.py` (measure_cost_ratio rewrite),
  `benchmarks/run_bench.py` (build_sweep star grid, `--full`/`--repeats`/`--max-new`, c(B)
  in batch ablation, instrumentation), `tests/test_metrics.py` (decode-regime test),
  `STATUS.md`.

## Immediate next steps (when resuming)

1. **Push** (once the user asks), so the fresh Colab T4 pulls the new harness.
2. User re-runs Cell D: **`python benchmarks/run_bench.py --config bench-t4 --repeats 8`**
   (recommended — ~2 h fresh, α unchanged). Watch config-1's DONE time; if contended,
   Ctrl-C and relaunch `--repeats 6 --resume`. Checkpoints every config.
3. Expect in the output: the labelled B=1 launch-bound `c`, and `c(B)` per batch in the
   ablation — the headline check is whether `c(B)` falls toward ~0.17 as B grows.
4. Then P6 theory-vs-measured plot (uses `c(B)`, not one scalar) and fill README tables
   from `results/bench_bench-t4.json`.

_Reminder: dev-machine timings are never publishable. Only the T4 `results/bench_bench-t4.json`
feeds the README._
