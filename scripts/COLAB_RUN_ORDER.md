# Colab run order

Run these four cells in order on a **T4 GPU** runtime. Each one depends on the ones before it, so stop
if a cell fails. They are separate so that it is clear which check failed. Each prints
`COLAB_RELEASE_TAG` and the environment details.

**Once per session:** run the two bootstrap cells in `scripts/colab_bootstrap.py`. They install
`transformers==4.57.6`, restart the runtime and check the version before any model loads.

### Cell A: shadow check on Qwen fp16 (single-row and batched)
```python
!cd /content/specdec && python scripts/colab_run_all.py --stage shadow
```
Measures τ and checks cache rollback for grouped-query attention, for the single-row and the batched
decoder. If this fails, the cache is wrong and the timing and α numbers below mean nothing. Writes
`results/shadow_check_qwen_colab.json`.

### Cell B: chat-template ablation
```python
!cd /content/specdec && python -c "import sys; sys.path.insert(0,'.'); \
from specdec.models import load_pair; from benchmarks.run_bench import ablation_chat_template_common_mode; \
import json; p=load_pair('bench-t4'); \
print(json.dumps(ablation_chat_template_common_mode(p, p.device), indent=2))"
```
Checks that the chat template changes α by about the same amount in every domain. If it doesn't, the
cross-domain α numbers need a caveat.

### Cell C: contamination probe (surprisal per domain)
```python
!cd /content/specdec && python scripts/colab_run_all.py --stage surprisal
```
Gives the memorisation numbers to read next to each domain's α. Check `probe_strength`, especially for
`prose`. Writes `results/surprisal_qwen_colab.json`.

### Cell D: timing sweep, including batch sizes 1, 2, 4, 8, 16, 32
```python
!cd /content/specdec && python benchmarks/run_bench.py --config bench-t4 --resume
```
Produces the publishable numbers:

- `COLAB_RELEASE_TAG` and the environment details (GPU, driver, torch, cuda, attention implementation,
  commit SHA, mask floor).
- `c`, the draft/target cost ratio, with IQR and p90. The script prints a note if c > 0.3 at B=1. That
  value is launch-bound, so read it together with `c(B)` from the batch ablation. The FLOP ratio is
  ~0.17.
- `gather_fraction_of_iteration` per batch size. Re-aligning the cache costs more as B and length grow,
  like the compute-bound slowdown. If the share stays at a few percent, the speedup curve can be read
  directly. If it grows with B, mention it with the curve. In a smoke run on the dev CPU it was ~1.5% at
  every B.
- α per domain, tokens/sec, speedup, latency p50/p90/p99, time to first token, accepted-length
  histograms, peak memory and speedup by batch size.

Free sessions can be cut off, so results are saved after every config and `--resume` continues from
there. Writes `results/bench_bench-t4.json`.
