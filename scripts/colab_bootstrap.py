"""The Colab bootstrap: clone, install pinned deps, check versions, run the benchmark with
--resume.

It has to be two cells. Colab comes with transformers 5.13.1 and this project pins
4.57.6. The notebook keeps the already imported module in ``sys.modules``, so after
``pip install`` a later ``import transformers`` still returns 5.13.1, with no error. The
results would then come from a version that was neither pinned nor recorded.

So cell 1 installs and restarts the runtime, and cell 2 checks the version before any
model loads and stops if it is wrong. The earlier validation cell didn't have this
problem because it ran its check in a subprocess.
"""

# ======================= COLAB CELL 1 OF 2: INSTALL ========================
CELL_1 = r'''
# --- Cell 1/2: install pinned deps, then RESTART. Run this first. ---
import subprocess, sys, os

REPO_URL = "https://github.com/vivek-kumar9/speculative-decoding"   # <-- set me
REPO_DIR = "/content/specdec"

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)

# Colab's torch is not pinned (see requirements-base.txt). Pinning it
# would mean a ~2.5GB reinstall in every session. The correctness tests run
# on the Mac, and runs here are made reproducible by the runtime image.
print(subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", f"{REPO_DIR}/requirements-base.txt"],
    capture_output=True, text=True).stdout[-1500:])

print("\n" + "=" * 68)
print("RESTARTING RUNTIME. This is required:")
print("  Colab already imported transformers 5.13.1. sys.modules keeps it, so")
print("  `import transformers` would still return 5.13.1 even with 4.57.6 on")
print("  disk, and the results would come from the wrong version.")
print("After the restart, run Cell 2. Do not skip it.")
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

# ---- Check the version before any model loads. ----
import transformers
if transformers.__version__ != EXPECTED_TRANSFORMERS:
    raise RuntimeError(
        f"transformers is {transformers.__version__}, expected {EXPECTED_TRANSFORMERS}.\n"
        "The runtime was almost certainly not restarted after Cell 1: the kernel "
        "kept the preinstalled 5.13.1 in sys.modules and the import "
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
# records, so the numbers could not be compared across sessions.
if tuple(env["capability"]) != (7, 5):
    print(f"\n!! WARNING: capability {env['capability']}, expected (7, 5) for T4. "
          "The README's hardware block records a T4; a different GPU makes these "
          "numbers incomparable with the committed ones.")

# Runs are made reproducible by the runtime image, not the torch version.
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
# --resume matters because free sessions can be cut off at any time, and each
# config's JSON is written the moment it completes.
os.chdir(REPO_DIR)
subprocess.run(
    [sys.executable, "benchmarks/run_bench.py", "--config", "bench-t4", "--resume"],
    check=True,
)
'''

if __name__ == "__main__":
    print("=" * 72)
    print("COLAB CELL 1 OF 2: install, then restart")
    print("=" * 72)
    print(CELL_1)
    print("=" * 72)
    print("COLAB CELL 2 OF 2: run after the restart")
    print("=" * 72)
    print(CELL_2)
