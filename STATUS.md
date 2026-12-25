# Status

_Last updated: 2026-07-20_

Speculative decoding from scratch (Leviathan et al. 2023, arXiv:2211.17192; Chen et al.
2023, arXiv:2302.01318). The core doesn't use `model.generate(assistant_model=...)`. Every
number in the README has to come from a JSON file in `results/`.

Hardware:

- **Dev machine:** M1 MacBook Air 8 GB, no CUDA. Runs the correctness tests. No latency number
  from it goes into the README.
- **Benchmark machine:** Colab free T4 16 GB. All timing numbers come from here.
  `specdec/device.py` holds all `torch.cuda.*` and `torch.mps.*` calls and tags non-CUDA runs
  with `"publishable": false`.

Benchmark pair: draft `Qwen/Qwen2.5-0.5B-Instruct`, target `Qwen/Qwen2.5-3B-Instruct`, fp16,
sdpa (`configs/bench-t4.yaml`). The T4 is Turing SM 7.5, so FlashAttention-2 isn't available.
The dev pair is from the gpt2 family and runs on CPU.

## Progress

| Phase | State | Where |
|---|---|---|
| P0-P2: scaffold, device handling, seeding, core decoder | done | |
| P3: distributional equivalence (Tier 0 algebra, Tier 1 Monte Carlo, Tier 2 shadow check) | done | `tests/test_sampling.py`, `specdec/shadow.py`, commits c84911a to b2b2c61 (including 85a9d4e and 6ae9702) |
| P4: contamination probe and held-out prompt sets | done | `specdec/surprisal.py`, `benchmarks/prompts/`, commits 36fbdb1, fe8f366, d039a64, 7447e58 |
| P5: timing harness (environment info, c, chat-template ablation, sweep, batch ablation) | code done | `benchmarks/run_bench.py`, `specdec/metrics.py`, commits 9f70fb7, 416771d |
| Colab Cell A: Qwen fp16 cache correctness, single and batched | passed | τ=0.192, measured on the T4 |
| Colab Cell B: chat-template ablation | passed | the template affects all domains about equally, so α can be compared across domains |
| Colab Cell C: contamination probe on Qwen | passed | chat is flagged (delta −1.15 vs unseen text); the other domains are clean |
| Colab Cell D: the sweep (`run_bench.py --config bench-t4`) | code updated, not re-run yet | see below |
| P6: theory vs measured speedup plot | not started | needs Cell D |
| README results tables | TODO | needs Cell D |

Cells A, B and C ran on the Qwen fp16 pair on the T4. In Cell C, the chat prompts (OASST1, from
before the Qwen release) scored well below unseen text from the same domain, which points to
memorisation. This has to be mentioned next to the chat α. Prose, code and math were not
flagged.

## Cell D: the sweep

Two things were changed after the first attempt. Both were tested on the Mac in smoke mode, and
the sweep still has to be run again on a T4.

**1. `c` is now measured on a decode step.** The old code timed a prefill over the whole prompt
with `use_cache=False` at batch 1. That mostly measures launch overhead and gave `c=0.71`, while
the FLOP ratio is ~0.17. This isn't what `c` means in the Leviathan formula.

- `specdec/metrics.py::measure_cost_ratio` now times a cached single-token forward pass on a KV
  cache primed to 64 tokens. The cache is cropped back after each step, so every repeat times the
  same length. It takes `prime_len` and `batch_size` and records both.
- `run_bench.py::run_batch_ablation` measures `c` at each batch size and stores it as
  `c_at_batch` in every `B{n}` row. If `c(B)` falls towards ~0.17 as B grows, the value at B=1
  was launch-bound, and the batched speedup should be compared with `c(B)`.
- `result["c"]` is still the B=1 value and is labelled as launch-bound.
- Tested by `tests/test_metrics.py::test_measure_cost_ratio_decode_regime_primed_cache`.

**2. The default grid is smaller.** The full grid has 84 sweep configs plus 6 batch configs, 90
in total, and would take ~15-38 h. `run_bench.py::build_sweep` now changes one setting at a time around
(prose, γ=4, T=1.0):

- γ in {1,2,3,4,5,6,8}: 7 configs
- domains prose, code, math, chat at γ=4, T=1: 3 more
- temperatures 0, 0.7, 1.0 on prose at γ=4: 2 more

That is 12 sweep configs plus 6 batch configs, 18 in total. `--full` runs the 84-config grid at
repeats=20 and max_new=128.

The defaults are `STAR_REPEATS=12`, `STAR_MAX_NEW=96` and `n_prompts=12`. `--repeats` and
`--max-new` override them. Estimated run time, based on 166 s/prompt observed at 12 prompts, 20
repeats and 128 tokens (one forward pass takes ≈32 ms on a contended T4 and ≈22 ms on a fresh one).
The target is ~2 h, so the default is over it:

| repeats/max_new | α | fresh T4 | contended T4 |
|---|---|---|---|
| 12/96 (default) | unchanged | ~2.5 h | ~3.7 h |
| 8/96 (recommended) | unchanged | ~2.0 h | ~2.8 h |
| 6/96 | unchanged | ~1.7 h | ~2.4 h |
| 8/64 | noisier | ~1.4 h | ~1.9 h |

α is measured once per prompt outside the timing loop, so fewer repeats don't change it. A
smaller `max_new` does make it noisier. To save time, cut `--repeats`.

The run saves after every config and supports `--resume`. It prints the time for each config, so
after the first one it is clear how fast the T4 is, and the run can be stopped and restarted with
fewer repeats.

## Rules to keep

Each of these comes from a bug that was found earlier or that would give wrong numbers without an
error.

1. **τ is measured on the loaded model in every run.** `specdec/shadow.py::calibrate_tau`
   measures the clean chunk-order difference on the target and sets `tau = 20 × floor`
   (`TAU_MULTIPLE = 20.0`). Normal fp16 drift (~1e-3) is ~1000× fp32, so a τ from gpt2 on the CPU
   isn't valid for Qwen in fp16. On the T4 it came out as 0.192. τ, floor, device and dtype are
   saved with the results.

2. **The vocab mask starts at `len(tokenizer.get_vocab())`.** This includes added special tokens,
   and `tokenizer.vocab_size` doesn't. For Qwen2.5: vocab_size 151643, EOS 151645, specials up to
   151656, `len(get_vocab)` 151665, embedding padded to 151936. Masking at `vocab_size` would mask
   EOS. Without a mask, the residual `norm(max(0, p'−q'))` can put mass on an id that doesn't
   decode. The mask is the same for draft and target and is applied first in
   `apply_sampling_transform`, before temperature, top-k and top-p.

3. **The RNG generator is created on the same device as the tensors.**
   `specdec/seeding.py::make_generator(seed, device)` does this, and `specdec/models.py` takes
   `pair.device` from the target's parameters, so it includes the index (`cuda:0`).
   `specdec/sampling.py::_assert_generator_device` compares the device type, and the index only
   when both have one. Don't fix a mismatch by moving `probs`, because that samples off-device.
   Commits cf22841, a05dd51.

4. **`c` is the cost ratio of a decode step on a primed cache**, never of a prefill. Report `c(B)`
   per batch size.

5. **`repeats` doesn't affect α, but `max_new` does.** `n_prompts` stays at 12 because α per domain
   is a main result.

6. **α = accepted / evaluated** (Leviathan Def. 3.1), not accepted / proposed.

7. **The cache length is always `cache_len == seq_len − 1`**, checked exactly with `expect_lag`.
   Rollback uses `DynamicCache.crop()`.

8. **Draft and target go through the same sampling transform** before the accept test.

9. **On the 8 GB Mac, run one heavy job at a time.** Don't expand a probability vector to
   `(n, vocab)`, because it makes the machine swap. Use `sample_many`.

## Next steps

1. Re-run Cell D on a T4: `python benchmarks/run_bench.py --config bench-t4 --repeats 8`. If the T4
   is slow, restart with `--repeats 6 --resume`.
2. Check whether `c(B)` falls towards ~0.17 as B grows.
3. Make the theory vs measured plot with `c(B)` and fill in the README tables from
   `results/bench_bench-t4.json`.
