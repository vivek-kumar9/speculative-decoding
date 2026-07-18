# Colab run order — four cells, each a hard gate for the next

Run these in sequence on a **T4 GPU** runtime. Each is a precondition for the next:
if an earlier gate fails, everything downstream is void, so **do not proceed past a
failure**. Each prints `COLAB_RELEASE_TAG` and a full provenance block, and writes a
JSON under `results/`. Paste back the four results separately — four clean answers,
not one tangle.

**First, once per session:** run the two-cell bootstrap in `scripts/colab_bootstrap.py`
(install pinned `transformers==4.57.6`, **restart the runtime**, assert the version
before any model loads). Then:

---

### Cell A — shadow check on real Qwen fp16 (single-row AND per-row batched)
```python
!cd /content/specdec && python scripts/colab_run_all.py --stage shadow
```
Gate: live-τ calibration + GQA rollback + the ragged-acceptance batched decoder's
per-row cleanliness and fault localisation, all on real Qwen fp16. **If this fails,
the cache is wrong and every timing/α number below is meaningless.** Writes
`results/shadow_check_qwen_colab.json`.

### Cell B — chat-template common-mode ablation
```python
!cd /content/specdec && python -c "import sys; sys.path.insert(0,'.'); \
from specdec.models import load_pair; from benchmarks.run_bench import ablation_chat_template_common_mode; \
import json; p=load_pair('bench-t4'); \
print(json.dumps(ablation_chat_template_common_mode(p, p.device), indent=2))"
```
Gate: is the template's α effect common-mode across domains? If not, every
cross-domain α comparison below must be qualified — so fail fast on the assumption.

### Cell C — contamination probe (per-domain surprisal)
```python
!cd /content/specdec && python scripts/colab_run_all.py --stage surprisal
```
Gate: the memorization numbers you need beside each per-domain α before trusting it.
`prose` carries a `probe_strength` tripwire caveat — read it. Writes
`results/surprisal_qwen_colab.json`.

### Cell D — the main timing sweep (LAST), incl. batch ∈ {1,2,4,8,16,32}
```python
!cd /content/specdec && python benchmarks/run_bench.py --config bench-t4 --resume
```
Produces the publishable numbers. This cell prints, and the JSON records:

- **`COLAB_RELEASE_TAG`** and the full provenance block (GPU, driver, torch, cuda,
  attn_impl, commit SHA, mask floor).
- **c with IQR and p90** — `c (draft/target forward cost) = X (IQR .., p90 ..)`.
  ~0.1 is expected on Qwen 0.5B/3B fp16; the cell prints a loud flag if c > 0.3
  (a near-equal-size artifact would change the speedup story and the theory plot).
- **`gather_fraction_of_iteration` per B** — `B=32: speedup=.. gather_frac=X%`. The
  hole-free cache re-alignment scales with B and length, the same direction as the
  compute-bound decay, so the decay curve is only interpretable with this visible: if
  it stays a few percent, the curve is clean; if it grows with B, the decay carries
  that caveat. (Dev-CPU smoke: ~1.5%, flat across B — the real check is B=32 on the T4.)
- per-domain α with tokens/sec + speedup, latency p50/p90/p99, TTFT, accepted-length
  histograms, peak memory, and the batch-size speedup curve over B ∈ {1,2,4,8,16,32}.

Read each per-domain α beside its `results/surprisal_qwen_colab.json` entry (Cell C) —
especially `prose`, whose `probe_strength` marks it a gross-memorization tripwire only.
`--resume` checkpoints per config (free sessions get preempted). Writes
`results/bench_bench-t4.json`.

---

Why four and not one: folding them into a single run hides which gate failed and
produces one tangled artifact. Four cells give four auditable results, and a failure
stops the sequence at the right place.
