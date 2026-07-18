"""The Colab bootstrap: clone, install pinned deps, verify, run `make bench --resume`.

TWO CELLS, and the split is not cosmetic.

The import-caching trap
-----------------------
Colab preinstalls transformers 5.13.1. We pin 4.57.6. But a notebook kernel keeps
the already-imported module in ``sys.modules``, so after ``pip install`` a later
``import transformers`` **silently returns 5.13.1** even though 4.57.6 is on disk.
Nothing errors. Models load. The cache API behaves like 5.x. Every result is
produced by a version we did not pin and did not record.

The earlier validation cell dodged this only because it ran its check in a fresh
subprocess -- that isolation is why it passed, and it is not a property the
bootstrap inherits. So cell 1 installs and **restarts the runtime**; cell 2 asserts
the version *before any model loads* and dies loudly if it is wrong. A warning
would be useless here: the whole failure mode is that everything looks fine.
"""

# ======================= COLAB CELL 1 OF 2: INSTALL ========================
CELL_1 = r'''
# --- Cell 1/2: install pinned deps, then RESTART. Run this first. ---
import subprocess, sys, os

REPO_URL = "https://github.com/vivek-kumar9/speculative-decoding"   # <-- set me
REPO_DIR = "/content/specdec"

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)

# Colab's torch is deliberately NOT pinned -- see requirements-base.txt. Pinning it
# would mean a ~2.5GB reinstall per ephemeral session for no benefit: correctness
# lives on the Mac, and reproducibility here comes from the runtime image.
print(subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", f"{REPO_DIR}/requirements-base.txt"],
    capture_output=True, text=True).stdout[-1500:])

print("\n" + "=" * 68)
print("RESTARTING RUNTIME. This is mandatory, not tidiness:")
print("  Colab already imported transformers 5.13.1. sys.modules keeps it, so")
print("  `import transformers` would silently return 5.13.1 even with 4.57.6 on")
print("  disk -- and every result would come from an unpinned, unrecorded version.")
print("After the restart, run Cell 2. Do NOT skip it.")
print("=" * 68)

import IPython
IPython.get_ipython().kernel.do_shutdown(restart=True)
'''

# ================= COLAB CELL 2 OF 2: VERIFY, THEN BENCH ==================
CELL_2 = r'''
# --- Cell 2/2: run AFTER the restart. Asserts before it loads anything. ---
import json, os, platform, subprocess, sys

REPO_DIR = "/content/specdec"
EXPECTED_TRANSFORMERS = "4.57.6"

# ---- Assert BEFORE any model loads. Hard failure, not a warning. ----
import transformers
if transformers.__version__ != EXPECTED_TRANSFORMERS:
    raise RuntimeError(
        f"transformers is {transformers.__version__}, expected {EXPECTED_TRANSFORMERS}.\n"
        "The runtime was almost certainly not restarted after Cell 1: the kernel "
        "kept the preinstalled 5.13.1 in sys.modules and the import silently "
        "returned it. Re-run Cell 1, let it restart, then re-run this cell.\n"
        "Refusing to benchmark: specdec/cache.py depends on the 4.x cache API, and "
        "results from an unrecorded version are not publishable."
    )

import torch
env = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    "colab_runtime_tag": os.environ.get("COLAB_RELEASE_TAG"),
}
print(json.dumps(env, indent=2))

if not torch.cuda.is_available():
    raise RuntimeError(
        "no CUDA: Runtime -> Change runtime type -> T4 GPU. A CPU run would be "
        'tagged "publishable": false and cannot produce a README number.'
    )

# Turing (7,5) is expected. Ampere+ would mean a different GPU than the README
# records, which silently invalidates cross-session comparison.
if tuple(env["capability"]) != (7, 5):
    print(f"\n!! WARNING: capability {env['capability']}, expected (7, 5) for T4. "
          "The README's hardware block records a T4; a different GPU makes these "
          "numbers incomparable with the committed ones.")

# The runtime image is what pins reproducibility here, not the torch version.
RECORDED_RUNTIME = "release-colab-external-images_20260715-060047_RC00"
if env["colab_runtime_tag"] != RECORDED_RUNTIME:
    print(f"\n!! WARNING: runtime tag {env['colab_runtime_tag']!r} != recorded "
          f"{RECORDED_RUNTIME!r}. Results will be tagged publishable=false.")

# ---- Optional: cache weights to Drive so a re-run does not re-download 7GB ----
try:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"
    print("\nHF cache -> Drive (survives session loss)")
except Exception as e:
    print(f"\nDrive not mounted ({type(e).__name__}); weights re-download per session")

# ---- Bench, resuming anything already on disk ----
# --resume is not a nicety: free sessions get preempted without warning, and each
# config's JSON is written the moment it completes.
os.chdir(REPO_DIR)
subprocess.run(
    [sys.executable, "benchmarks/run_bench.py", "--config", "bench-t4", "--resume"],
    check=True,
)
'''

if __name__ == "__main__":
    print("=" * 72)
    print("COLAB CELL 1 OF 2 — install, then restart")
    print("=" * 72)
    print(CELL_1)
    print("=" * 72)
    print("COLAB CELL 2 OF 2 — run after the restart")
    print("=" * 72)
    print(CELL_2)
