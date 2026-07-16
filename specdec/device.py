"""Device and dtype resolution.

This module is the *only* place in the package permitted to touch
``torch.cuda.*`` or ``torch.mps.*``. Everything else goes through
:func:`sync`, :func:`resolve_device` and :func:`device_report`.

The reason for the rule is measurement integrity. CUDA kernel launches are
asynchronous, so a timed region that does not synchronise measures the time to
*enqueue* work, not to do it. Centralising the backend dispatch means a timing
harness cannot silently forget to synchronise on one backend while remembering
on another.

Publishability
--------------
Only CUDA is a valid benchmarking target for this project. The dev machine is a
fanless M1 Air that thermally throttles under sustained load, so any latency it
produces is unpublishable by construction, not by preference. :func:`is_publishable`
encodes that, and the benchmark harness stamps the answer into every results JSON.
"""

from __future__ import annotations

import platform
import subprocess
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch

_VALID_DEVICE_KINDS = ("cuda", "mps", "cpu")

# Only CUDA produces numbers that may enter the README. See module docstring.
_PUBLISHABLE_KINDS = frozenset({"cuda"})

_NON_PUBLISHABLE_BANNER = """
================================================================================
!!  NON-PUBLISHABLE BENCHMARK RUN                                             !!
================================================================================
  Device resolved to: {kind}
  Only 'cuda' is a valid benchmarking target for this project.

  Timing numbers from this device MUST NOT enter the README, plots, or any
  docstring. This run's JSON is tagged "publishable": false.

  Reason: the dev machine (Apple M1 Air, fanless) thermally throttles under
  sustained load, so its latencies are a function of case temperature as much
  as of the code under test. CPU timings are likewise not the target regime.

  Correctness results from this device ARE valid. Speed results are not.
================================================================================
""".strip()


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve a device string to a concrete ``torch.device``.

    ``requested=None`` or ``"auto"`` picks the best available backend in the
    order cuda > mps > cpu. An explicit request for an unavailable backend is an
    error rather than a silent downgrade: silently falling back to CPU is how a
    benchmark ends up measuring the wrong hardware and nobody notices.
    """
    if requested is None or requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    kind = requested.split(":")[0]
    if kind not in _VALID_DEVICE_KINDS:
        raise ValueError(
            f"unknown device {requested!r}; expected one of {_VALID_DEVICE_KINDS} or 'auto'"
        )
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' requested but MPS is not available")
    return torch.device(requested)


def sync(device: torch.device | str) -> None:
    """Block until all queued work on ``device`` has completed.

    Call this before *and* after every timed region. On CPU it is a no-op, which
    is correct: CPU work is already synchronous by the time the call returns.
    """
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()
    # cpu: no-op, execution is already synchronous.


def resolve_dtype(name: str | None, device: torch.device) -> torch.dtype:
    """Resolve a dtype name against a device, rejecting known-bad combinations.

    fp16 on CPU is rejected outright. PyTorch's CPU fp16 kernels are slow and
    have accumulation behaviour that differs from the accelerator path, which
    would make a CPU correctness result a poor proxy for the GPU one.
    """
    if name is None or name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32

    aliases = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in aliases:
        raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(aliases)}")
    dtype = aliases[name]

    if dtype is torch.float16 and device.type == "cpu":
        raise ValueError(
            "fp16 on CPU is not supported by this project: the CPU fp16 kernels have "
            "different accumulation behaviour and would make CPU correctness results a "
            "poor proxy for GPU. Use fp32 on CPU."
        )
    return dtype


def is_publishable(device: torch.device | str) -> bool:
    """Whether timing numbers from ``device`` may enter the README."""
    return torch.device(device).type in _PUBLISHABLE_KINDS


def warn_if_not_publishable(device: torch.device | str) -> bool:
    """Print a loud banner if ``device`` cannot produce publishable timings.

    Returns the publishability flag so callers can stamp it into results JSON.
    """
    if is_publishable(device):
        return True
    kind = torch.device(device).type
    print(_NON_PUBLISHABLE_BANNER.format(kind=kind), flush=True)
    warnings.warn(
        f"benchmark running on non-publishable device {kind!r}; "
        'results tagged "publishable": false',
        RuntimeWarning,
        stacklevel=2,
    )
    return False


def _nvidia_smi(query: str) -> str | None:
    """Run nvidia-smi for a comma-separated query, or return None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def gpu_clocks() -> dict[str, float] | None:
    """Sample SM clock (MHz) and GPU temperature (C), or None if not on NVIDIA.

    Used by the benchmark harness to detect thermal/power throttling across a
    long Colab session.
    """
    raw = _nvidia_smi("clocks.sm,temperature.gpu")
    if raw is None:
        return None
    first = raw.splitlines()[0]
    try:
        sm_mhz, temp_c = (part.strip() for part in first.split(","))
        return {"sm_clock_mhz": float(sm_mhz), "temperature_c": float(temp_c)}
    except ValueError:
        return None


def peak_memory_bytes(device: torch.device | str) -> int | None:
    """Peak allocated memory on ``device`` since the last reset, if measurable."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return int(torch.cuda.max_memory_allocated(dev))
    if dev.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def reset_peak_memory(device: torch.device | str) -> None:
    """Reset the peak-memory counter on ``device``, where one exists."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


@dataclass(frozen=True)
class DeviceReport:
    """Everything about the execution environment that belongs in a results JSON."""

    device: str
    publishable: bool
    torch_version: str
    cuda_version: str | None
    gpu_name: str | None
    driver_version: str | None
    python_version: str
    platform: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "publishable": self.publishable,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "python_version": self.python_version,
            "platform": self.platform,
            **self.extra,
        }


def device_report(device: torch.device | str) -> DeviceReport:
    """Collect environment provenance for a results JSON.

    ``torch_version`` is *recorded, not pinned*, on the benchmark machine: Colab
    ships its own torch build and reinstalling it per session costs more than the
    pin buys. Reproducibility there comes from pinning the Colab runtime image.
    """
    dev = torch.device(device)
    gpu_name: str | None = None
    driver: str | None = None
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(dev)
        driver = _nvidia_smi("driver_version")
    elif dev.type == "mps":
        gpu_name = platform.processor() or "apple-silicon"

    return DeviceReport(
        device=str(dev),
        publishable=is_publishable(dev),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda if dev.type == "cuda" else None,
        gpu_name=gpu_name,
        driver_version=driver,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )
