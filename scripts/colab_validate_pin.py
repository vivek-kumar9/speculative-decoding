#!/usr/bin/env python
"""Validate the transformers pin against Colab BEFORE relying on it.

Paste this whole file into a single Colab cell (or run it there). It answers one
question: does `transformers==4.57.6` co-operate with Colab's preinstalled torch,
and does `DynamicCache.crop()` still roll a cache back bit-identically *on CUDA*?

Why this exists
---------------
`crop()` was verified on the dev machine (macOS, CPU, torch 2.9.1). That does not
transfer. Colab ships its own torch and its own transformers, and the pin has never
met either. If they do not co-operate, the benchmark machine effectively does not
exist -- and the natural time to discover that is Phase 4, after all the correctness
work is already done and the schedule has no slack left.

The blast radius is contained to specdec/cache.py: it is the only module that
touches the cache API, so a forced migration to transformers 5.x would be scoped
there rather than spread through the decoder.

This script is deliberately standalone -- no specdec import, no repo clone -- so it
can run on a bare Colab runtime before anything else is set up.
"""

# ============================ COLAB CELL START ============================
import json
import os
import platform
import subprocess
import sys

REPORT = {}


def _run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return None


print("=" * 72)
print("ENVIRONMENT (before install)")
print("=" * 72)

REPORT["python_version"] = platform.python_version()
print(f"python                : {platform.python_version()}")

try:
    import torch as _t

    REPORT["torch_preinstalled"] = _t.__version__
    REPORT["cuda_version"] = _t.version.cuda
    REPORT["cuda_available"] = _t.cuda.is_available()
    REPORT["gpu_name"] = _t.cuda.get_device_name(0) if _t.cuda.is_available() else None
    print(f"torch (preinstalled)  : {_t.__version__}")
    print(f"torch.version.cuda    : {_t.version.cuda}")
    print(f"cuda available        : {_t.cuda.is_available()}")
    print(f"gpu                   : {REPORT['gpu_name']}")
except ImportError:
    REPORT["torch_preinstalled"] = None
    print("torch                 : NOT PRESENT (unexpected on Colab)")

try:
    import transformers as _tf

    REPORT["transformers_preinstalled"] = _tf.__version__
    print(f"transformers (pre)    : {_tf.__version__}")
except ImportError:
    REPORT["transformers_preinstalled"] = None
    print("transformers (pre)    : not present")

# The runtime image string is what actually pins reproducibility on Colab -- the
# torch version is downstream of it. Record whatever the runtime exposes.
runtime_bits = {
    "COLAB_RELEASE_TAG": os.environ.get("COLAB_RELEASE_TAG"),
    "COLAB_GPU": os.environ.get("COLAB_GPU"),
    "TBE_RUNTIME_ADDR": os.environ.get("TBE_RUNTIME_ADDR"),
}
REPORT["colab_runtime"] = runtime_bits
REPORT["nvidia_smi"] = _run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
print(f"COLAB_RELEASE_TAG     : {runtime_bits['COLAB_RELEASE_TAG']}")
print(f"nvidia-smi            : {REPORT['nvidia_smi']}")

# ------------------------------------------------------------------------
# Install the pin WITHOUT touching torch. If pip tries to pull a different
# torch, that itself is the incompatibility we are looking for -- so we watch
# for it rather than let it happen silently.
# ------------------------------------------------------------------------
print()
print("=" * 72)
print("INSTALLING transformers==4.57.6 (torch must NOT be touched)")
print("=" * 72)

torch_before = REPORT.get("torch_preinstalled")
pip_out = _run(f"{sys.executable} -m pip install 'transformers==4.57.6' 2>&1 | tail -15")
print(pip_out)

touched_torch = bool(pip_out) and ("Uninstalling torch-" in pip_out or "Downloading torch-" in pip_out)
REPORT["pip_touched_torch"] = touched_torch
if touched_torch:
    print("\n!! WARNING: pip moved torch. The pin is not torch-neutral on this runtime.")

# transformers must be re-imported in a fresh interpreter to pick up the new
# version; in Colab the kernel may need a restart. Do the real check in a
# subprocess so this cell is correct either way.
CHECK = r'''
import json, sys, torch, transformers
from transformers import AutoModelForCausalLM, DynamicCache

out = {"torch": torch.__version__, "transformers": transformers.__version__,
       "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}

# 1) Does the API we depend on still exist, with the signature we call?
c = DynamicCache()
out["has_crop"] = hasattr(c, "crop")
out["has_get_seq_length"] = hasattr(c, "get_seq_length")
if not out["has_crop"]:
    out["verdict"] = "FAIL: DynamicCache.crop is gone"
    print("SPECDEC_RESULT " + json.dumps(out)); sys.exit(0)

import inspect
out["crop_signature"] = str(inspect.signature(DynamicCache.crop))

# 2) The real check: crop-then-replay must be bit-identical to a clean history,
#    ON CUDA, in the dtype the benchmark will actually use.
dev = "cuda" if torch.cuda.is_available() else "cpu"
out["device_tested"] = dev
model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float16 if dev=="cuda" else torch.float32).to(dev).eval()

prefix   = torch.arange(8, device=dev).unsqueeze(0)
rejected = torch.tensor([[100, 200, 300, 400]], device=dev)   # drafted, then rejected
real     = torch.tensor([[42, 43]], device=dev)               # actually committed

with torch.inference_mode():
    # Path A: draft, roll back, replay.
    ca = DynamicCache()
    model(input_ids=prefix,   past_key_values=ca, use_cache=True)
    model(input_ids=rejected, past_key_values=ca, use_cache=True)
    len_before = ca.get_seq_length()
    ca.crop(8)
    len_after = ca.get_seq_length()
    out_a = model(input_ids=real, past_key_values=ca, use_cache=True).logits

    # Path B: the clean history that never saw the rejected tokens.
    cb = DynamicCache()
    model(input_ids=prefix, past_key_values=cb, use_cache=True)
    out_b = model(input_ids=real, past_key_values=cb, use_cache=True).logits

out["len_before_crop"] = int(len_before)
out["len_after_crop"]  = int(len_after)
out["crop_truncates"]  = (int(len_before) == 12 and int(len_after) == 8)
max_abs = (out_a.float() - out_b.float()).abs().max().item()
out["max_abs_logit_diff"] = max_abs
out["bit_identical"] = bool(torch.equal(out_a, out_b))

# fp16 on CUDA is not bit-exact across differing kernel paths in general, so we
# assert a tight numeric bound and report exact equality separately.
tol = 1e-3 if dev == "cuda" else 1e-5
out["tolerance"] = tol
out["rollback_ok"] = bool(out["crop_truncates"] and max_abs < tol)
out["verdict"] = "PASS" if out["rollback_ok"] else "FAIL"
print("SPECDEC_RESULT " + json.dumps(out))
'''

print()
print("=" * 72)
print("RUNNING crop-then-replay bit-identity check ON CUDA")
print("=" * 72)

with open("/tmp/_specdec_check.py", "w") as fh:
    fh.write(CHECK)

proc = subprocess.run([sys.executable, "/tmp/_specdec_check.py"], capture_output=True, text=True, timeout=900)
raw = proc.stdout + proc.stderr
line = next((l for l in raw.splitlines() if l.startswith("SPECDEC_RESULT ")), None)

if line is None:
    print(raw[-3000:])
    print("\n" + "=" * 72)
    print("RESULT: FAIL — the check did not complete. Output above.")
    print("=" * 72)
else:
    res = json.loads(line[len("SPECDEC_RESULT "):])
    REPORT.update(res)
    print(f"torch                 : {res['torch']}")
    print(f"transformers          : {res['transformers']}")
    print(f"device tested         : {res['device_tested']}")
    print(f"DynamicCache.crop     : {'present ' + res.get('crop_signature','') if res['has_crop'] else 'MISSING'}")
    print(f"crop truncates 12->8  : {res.get('crop_truncates')}")
    print(f"max |logit diff|      : {res.get('max_abs_logit_diff'):.3e}  (tol {res.get('tolerance')})")
    print(f"bit-identical         : {res.get('bit_identical')}")
    print()
    print("=" * 72)
    print(f"RESULT: {res['verdict']}")
    if res["verdict"] == "PASS":
        print("transformers==4.57.6 co-operates with Colab's torch; rollback is sound on CUDA.")
    else:
        print("The pin does NOT work on this runtime. Paste this whole output back.")
        print("Blast radius is specdec/cache.py only.")
    print("=" * 72)

print()
print("--- PASTE EVERYTHING BELOW THIS LINE BACK ---")
print(json.dumps(REPORT, indent=2, default=str))
# ============================= COLAB CELL END =============================
