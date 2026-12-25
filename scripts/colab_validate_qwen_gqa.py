"""Checks DynamicCache.crop() on the benchmark pair (Qwen2, GQA, fp16, T4).

Paste into one Colab cell on a T4 runtime.

The first validation cell tested crop() on gpt2, which uses multi-head attention
(num_key_value_heads == num_attention_heads). Qwen2 uses grouped-query attention, where
several query heads share one KV head, so its cache tensors have a different head
dimension and need their own test.

This also uses fp16, the benchmark dtype, and not fp32. It reports peak VRAM after loading, out of the T4's 16GB. It prints
num_attention_heads and num_key_value_heads for both models to show that GQA was really
tested.
"""

# ============================ COLAB CELL START ============================
import json
import os
import subprocess
import sys

import torch

REPO = {}

print("=" * 72)
print("Qwen2 GQA cache-rollback validation")
print("=" * 72)
print(f"torch        : {torch.__version__} | cuda {torch.version.cuda}")
print(f"gpu          : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
print(f"capability   : {cap}  (T4 = (7, 5) Turing; FA2 needs (8, 0)+)")
# The runtime image is what makes Colab runs reproducible, so every script prints it and
# saves it in the results JSON.
print(f"runtime tag  : {os.environ.get('COLAB_RELEASE_TAG')}")

if not torch.cuda.is_available():
    print("\n!! FAIL: no CUDA. Runtime -> Change runtime type -> T4 GPU.")
    raise SystemExit

out = subprocess.run(
    f"{sys.executable} -m pip install 'transformers==4.57.6' 2>&1 | tail -3",
    shell=True, capture_output=True, text=True,
).stdout
print("\n--- pip ---\n" + out)

# Run in a new interpreter. The notebook keeps the already imported transformers
# (5.13.1) in sys.modules, so an import here would return the old version. The bootstrap
# restarts the runtime for this reason. This cell is standalone, so it uses a
# subprocess.
CHECK = r'''
import json, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

o = {"transformers": transformers.__version__, "torch": torch.__version__}
assert transformers.__version__ == "4.57.6", f"got {transformers.__version__}"

PAIR = {"draft": "Qwen/Qwen2.5-0.5B-Instruct", "target": "Qwen/Qwen2.5-3B-Instruct"}
dev = "cuda"
torch.cuda.reset_peak_memory_stats()

models = {}
for role, name in PAIR.items():
    m = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16, attn_implementation="sdpa"
    ).to(dev).eval()
    models[role] = m
    nh = m.config.num_attention_heads
    nkv = getattr(m.config, "num_key_value_heads", nh)
    o[role] = {
        "model": name,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "is_gqa": nkv != nh,
        "gqa_group_size": nh // nkv,
        "head_dim": m.config.hidden_size // nh,
        "attn_impl": m.config._attn_implementation,
        "vocab_size": m.config.vocab_size,
    }

o["peak_vram_after_load_gb"] = torch.cuda.max_memory_allocated() / 1024**3
o["total_vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3

# Tokenizer compatibility.
td = AutoTokenizer.from_pretrained(PAIR["draft"])
tt = AutoTokenizer.from_pretrained(PAIR["target"])
o["tokenizers_identical"] = td.get_vocab() == tt.get_vocab()
o["tokenizer_vocab_size"] = len(td.get_vocab())

# The crop-then-replay bit-identity check, per model, on the GQA cache.
results = {}
for role, m in models.items():
    pre  = torch.tensor([[100, 200, 300, 400, 500, 600, 700, 800]], device=dev)
    rej  = torch.tensor([[1000, 1100, 1200, 1300]], device=dev)  # drafted, rejected
    real = torch.tensor([[42, 43]], device=dev)                  # actually committed
    with torch.inference_mode():
        a = DynamicCache()
        m(input_ids=pre, past_key_values=a, use_cache=True)
        m(input_ids=rej, past_key_values=a, use_cache=True)
        before = a.get_seq_length()
        # Prove crop is slicing a GQA-shaped tensor, not an MHA one.
        kv_shape = tuple(a.layers[0].keys.shape)
        a.crop(8)
        after = a.get_seq_length()
        la = m(input_ids=real, past_key_values=a, use_cache=True).logits

        b = DynamicCache()
        m(input_ids=pre, past_key_values=b, use_cache=True)
        lb = m(input_ids=real, past_key_values=b, use_cache=True).logits

    diff = (la.float() - lb.float()).abs().max().item()
    results[role] = {
        "kv_cache_shape_before_crop": kv_shape,   # (batch, n_kv_heads, seq, head_dim)
        "len_before": int(before), "len_after": int(after),
        "crop_truncates": (int(before) == 12 and int(after) == 8),
        "max_abs_logit_diff": diff,
        "bit_identical": bool(torch.equal(la, lb)),
        # fp16 accumulation is not bit-exact across differing kernel paths in
        # general, so a tight numeric bound is the real gate; exact equality is
        # reported separately as a stronger-than-required observation.
        "rollback_ok": bool((int(before) == 12 and int(after) == 8) and diff < 1e-3),
    }
o["rollback"] = results
o["verdict"] = "PASS" if all(r["rollback_ok"] for r in results.values()) else "FAIL"
if not (o["draft"]["is_gqa"] and o["target"]["is_gqa"]):
    o["verdict"] = "FAIL: expected GQA but got MHA, so GQA was not tested"
if not o["tokenizers_identical"]:
    o["verdict"] = "FAIL: Qwen draft/target tokenizers differ"
print("SPECDEC_QWEN " + json.dumps(o))
'''

with open("/tmp/_qwen_check.py", "w") as fh:
    fh.write(CHECK)

proc = subprocess.run([sys.executable, "/tmp/_qwen_check.py"], capture_output=True, text=True, timeout=3600)
raw = proc.stdout + proc.stderr
line = next((l for l in raw.splitlines() if l.startswith("SPECDEC_QWEN ")), None)

print("=" * 72)
if line is None:
    print("RESULT: FAIL. Check did not complete:\n")
    print(raw[-3000:])
else:
    r = json.loads(line[len("SPECDEC_QWEN "):])
    r["colab_release_tag"] = os.environ.get("COLAB_RELEASE_TAG")
    for role in ("draft", "target"):
        d = r[role]
        print(f"{role:6s} {d['model']}")
        print(f"       heads: {d['num_attention_heads']} attn / {d['num_key_value_heads']} kv "
              f"-> {'GQA 1:%d' % d['gqa_group_size'] if d['is_gqa'] else 'MHA'}"
              f" | head_dim {d['head_dim']} | attn {d['attn_impl']}")
        rb = r["rollback"][role]
        print(f"       kv cache shape (B, n_kv, T, d): {rb['kv_cache_shape_before_crop']}")
        print(f"       crop {rb['len_before']} -> {rb['len_after']} | "
              f"max|diff| {rb['max_abs_logit_diff']:.3e} | bit-identical {rb['bit_identical']}")
    print(f"\ntokenizers identical : {r['tokenizers_identical']} (vocab {r['tokenizer_vocab_size']})")
    print(f"peak VRAM after load : {r['peak_vram_after_load_gb']:.2f} GB / {r['total_vram_gb']:.2f} GB")
    print("=" * 72)
    print("RESULT:", r["verdict"])
    print("=" * 72)
    print("\n--- PASTE BACK ---")
    print(json.dumps(r, indent=2))
# ============================= COLAB CELL END =============================
