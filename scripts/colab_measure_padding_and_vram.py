"""Measure Qwen2 vocab-padding mass and KV-cache headroom on the T4. One cell.

Two questions, both measured rather than argued:

1. **How much softmax mass sits on untrained padding rows?**
   Qwen2.5 has ``len(tokenizer)=151665`` but ``config.vocab_size=151936`` -- 271
   untrained rows that decode to no token. They still carry logits. The residual
   ``norm(max(0, p'-q'))`` spans the whole vector and the two models' untrained
   rows are independently arbitrary, so a rejection can emit an undecodable id. An
   all-zero embedding row gives logit 0.0, which out-ranks every rare-but-real
   token with a negative logit.

   This cell reports the mass at temperature=1.0 with no top-p, over real prefixes,
   for both models -- so the fix is justified by a number rather than by the
   argument alone. The mask ships regardless (the failure mode is a correctness
   bug, not a frequency question), but the magnitude belongs in the record.

2. **How much VRAM does the KV cache actually need?**
   Computed from the configs, not assumed. GQA makes the cache far smaller than an
   MHA intuition suggests, which is what decides how far the batch ablation can run.
"""

# ============================ COLAB CELL START ============================
import json
import os
import subprocess
import sys

print(subprocess.run(f"{sys.executable} -m pip install -q 'transformers==4.57.6'",
                     shell=True, capture_output=True, text=True).stdout[-400:])

CHECK = r'''
import json, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
assert transformers.__version__ == "4.57.6", transformers.__version__

DRAFT, TARGET = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
dev = "cuda"
o = {"transformers": transformers.__version__, "torch": torch.__version__,
     "cuda": torch.version.cuda,
     "gpu": torch.cuda.get_device_name(0),
     "capability": list(torch.cuda.get_device_capability(0))}

tok = AutoTokenizer.from_pretrained(TARGET)
n_real = len(tok.get_vocab())
o["tokenizer_vocab_size"] = n_real

PREFIXES = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Q: What is 17 times 4?\nA:",
    "User: Explain gravity simply.\nAssistant:",
    "Once upon a time, in a village at the edge of",
]

torch.cuda.reset_peak_memory_stats()
# fp32 for the distribution study: keep numerics comparable to the Mac rather than
# introducing an fp16 confound into a question about distributions.
o["dtype_for_padding_measurement"] = "float32"

for role, name in (("draft", DRAFT), ("target", TARGET)):
    m = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    cfg = m.config
    n_model = cfg.vocab_size
    pad = n_model - n_real

    masses, maxes, argmax_in_pad = [], [], 0
    with torch.inference_mode():
        for p in PREFIXES:
            ids = tok(p, return_tensors="pt").input_ids.to(dev)
            logits = m(input_ids=ids).logits[0, -1, :].float()
            probs = logits.softmax(-1)          # temperature=1.0, no top-p
            masses.append(probs[n_real:].sum().item())
            maxes.append(probs[n_real:].max().item() if pad else 0.0)
            if int(logits.argmax()) >= n_real:
                argmax_in_pad += 1

    nh = cfg.num_attention_heads
    nkv = getattr(cfg, "num_key_value_heads", nh)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // nh)
    layers = cfg.num_hidden_layers
    # K and V, 2 bytes each in fp16, per token: 2 (K,V) * nkv * head_dim * layers.
    kv_bytes_per_token_fp16 = 2 * nkv * head_dim * layers * 2

    o[role] = {
        "model": name,
        "model_vocab_size": n_model,
        "padding_rows": pad,
        "padding_mass_per_prefix": masses,
        "padding_mass_mean": sum(masses) / len(masses),
        "padding_mass_max": max(masses),
        "largest_single_padding_prob": max(maxes),
        "prefixes_where_argmax_is_padding": argmax_in_pad,
        "num_attention_heads": nh, "num_key_value_heads": nkv,
        "gqa_group": nh // nkv, "head_dim": head_dim, "layers": layers,
        "kv_bytes_per_token_fp16": kv_bytes_per_token_fp16,
        "kv_kb_per_token_fp16": kv_bytes_per_token_fp16 / 1024,
    }
    del m
    torch.cuda.empty_cache()

o["peak_vram_gb_fp32_sequential"] = torch.cuda.max_memory_allocated() / 1024**3
o["total_vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
print("SPECDEC_PAD " + json.dumps(o))
'''
open("/tmp/_pad.py", "w").write(CHECK)
p = subprocess.run([sys.executable, "/tmp/_pad.py"], capture_output=True, text=True, timeout=3600)
raw = p.stdout + p.stderr
line = next((l for l in raw.splitlines() if l.startswith("SPECDEC_PAD ")), None)

# The runtime image is what pins reproducibility here; record it on EVERY script.
tag = os.environ.get("COLAB_RELEASE_TAG")
print("=" * 74)
print(f"COLAB_RELEASE_TAG : {tag}")

if line is None:
    print("FAIL — check did not complete:\n", raw[-3000:])
else:
    r = json.loads(line[len("SPECDEC_PAD "):])
    r["colab_release_tag"] = tag
    print(f"gpu               : {r['gpu']} | capability {r['capability']} | torch {r['torch']}")
    print(f"tokenizer vocab   : {r['tokenizer_vocab_size']}")
    print()
    print("--- vocab padding: softmax mass on untrained rows (T=1.0, no top-p) ---")
    for role in ("draft", "target"):
        d = r[role]
        print(f"{role:6s} vocab {d['model_vocab_size']} = {r['tokenizer_vocab_size']} real "
              f"+ {d['padding_rows']} untrained")
        print(f"       mass on padding: mean {d['padding_mass_mean']:.3e}  "
              f"max {d['padding_mass_max']:.3e}")
        print(f"       largest single padding prob: {d['largest_single_padding_prob']:.3e}")
        print(f"       prefixes where argmax IS padding: "
              f"{d['prefixes_where_argmax_is_padding']}/5")
    print()
    print("--- KV cache per token (fp16), computed from configs ---")
    for role in ("draft", "target"):
        d = r[role]
        print(f"{role:6s} {d['num_attention_heads']} attn / {d['num_key_value_heads']} kv "
              f"(GQA 1:{d['gqa_group']}), head_dim {d['head_dim']}, {d['layers']} layers")
        print(f"       -> {d['kv_kb_per_token_fp16']:.1f} KB/token")
    tot_kv = (r["draft"]["kv_bytes_per_token_fp16"] + r["target"]["kv_bytes_per_token_fp16"])
    print(f"\ncombined draft+target: {tot_kv/1024:.1f} KB/token")
    print(f"total VRAM {r['total_vram_gb']:.2f} GB")
    for B in (1, 2, 4, 8, 16, 32, 64):
        for L in (1024,):
            print(f"  B={B:<3d} L={L}: KV = {B*L*tot_kv/1024**3:.3f} GB")
    print("\n--- PASTE BACK ---")
    print(json.dumps(r, indent=2))
# ============================= COLAB CELL END =============================
