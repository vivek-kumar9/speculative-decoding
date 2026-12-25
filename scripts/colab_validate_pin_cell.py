import os, sys, json, platform, subprocess
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()

import torch
print("python      :", platform.python_version())
print("torch (pre) :", torch.__version__, "| cuda:", torch.version.cuda,
      "| avail:", torch.cuda.is_available())
print("gpu         :", sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"))
print("runtime tag :", os.environ.get("COLAB_RELEASE_TAG"))
try:
    import transformers; print("transformers:", transformers.__version__, "(preinstalled)")
except ImportError: print("transformers: absent")

before = torch.__version__
out = sh(f"{sys.executable} -m pip install 'transformers==4.57.6' 2>&1 | tail -4")
print("\n--- pip ---\n" + out)
if "Uninstalling torch-" in out or "Downloading torch-" in out:
    print("!! WARNING: pip changed torch, so the pin is not torch-neutral here")

CHECK = r'''
import json, torch, transformers, inspect
from transformers import AutoModelForCausalLM, DynamicCache
o = {"torch": torch.__version__, "transformers": transformers.__version__,
     "cuda": torch.version.cuda}
o["has_crop"] = hasattr(DynamicCache(), "crop")
if not o["has_crop"]:
    o["verdict"] = "FAIL: DynamicCache.crop is gone"; print("R "+json.dumps(o)); raise SystemExit
o["crop_sig"] = str(inspect.signature(DynamicCache.crop))
dev = "cuda" if torch.cuda.is_available() else "cpu"
o["device"] = dev
m = AutoModelForCausalLM.from_pretrained(
    "gpt2", dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
pre = torch.arange(8, device=dev).unsqueeze(0)
rej = torch.tensor([[100, 200, 300, 400]], device=dev)   # drafted then rejected
real = torch.tensor([[42, 43]], device=dev)              # actually committed
with torch.inference_mode():
    a = DynamicCache()
    m(input_ids=pre, past_key_values=a, use_cache=True)
    m(input_ids=rej, past_key_values=a, use_cache=True)
    o["len_before"] = a.get_seq_length(); a.crop(8); o["len_after"] = a.get_seq_length()
    la = m(input_ids=real, past_key_values=a, use_cache=True).logits
    b = DynamicCache()
    m(input_ids=pre, past_key_values=b, use_cache=True)
    lb = m(input_ids=real, past_key_values=b, use_cache=True).logits
o["crop_truncates"] = (o["len_before"] == 12 and o["len_after"] == 8)
o["max_abs_diff"] = (la.float() - lb.float()).abs().max().item()
o["bit_identical"] = bool(torch.equal(la, lb))
tol = 1e-3 if dev == "cuda" else 1e-5
o["verdict"] = "PASS" if (o["crop_truncates"] and o["max_abs_diff"] < tol) else "FAIL"
print("R " + json.dumps(o))
'''
open("/tmp/c.py", "w").write(CHECK)
p = subprocess.run([sys.executable, "/tmp/c.py"], capture_output=True, text=True)
line = next((l for l in (p.stdout + p.stderr).splitlines() if l.startswith("R ")), None)
print("\n" + "=" * 60)
if not line:
    print("RESULT: FAIL. Check crashed:\n", (p.stdout + p.stderr)[-2000:])
else:
    r = json.loads(line[2:]); print(json.dumps(r, indent=2))
    print("=" * 60); print("RESULT:", r["verdict"])
print("=" * 60)
