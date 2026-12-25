"""Device and dtype resolution.

This is the only module in the package that uses ``torch.cuda.*`` or ``torch.mps.*``.
Everything else calls :func:`sync`, :func:`resolve_device` and :func:`device_report`.

CUDA kernel launches are asynchronous, so a timed region without a sync measures how
long it takes to queue the work and not to do it. With the backend calls in one place,
the timing code can't miss the sync on one backend.

Only CUDA numbers are publishable. The dev machine is a fanless M1 Air that throttles
under sustained load, so its latencies aren't valid. :func:`is_publishable` encodes
this, and the benchmark saves the answer in every results JSON.
"""

from __future__ import annotations

import platform
import subprocess
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch

_VALID_DEVICE_KINDS = ("cuda", "mps", "cpu")

# Only CUDA numbers may go into the README. See the module docstring.
_PUBLISHABLE_KINDS = frozenset({"cuda"})

_NON_PUBLISHABLE_BANNER = """
================================================================================
!!  NON-PUBLISHABLE BENCHMARK RUN                                             !!
================================================================================
  Device resolved to: {kind}
  Only 'cuda' is a valid benchmarking target for this project.

  Timing numbers from this device must not go into the README, plots, or any
  docstring. This run's JSON is tagged "publishable": false.

  Reason: the dev machine (Apple M1 Air, fanless) thermally throttles under
  sustained load, so its latencies are a function of case temperature as much
  as of the code under test. CPU timings are likewise not the target regime.

  Correctness results from this device ARE valid. Speed results are not.
================================================================================
""".strip()


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve a device string to a ``torch.device``.

    ``requested=None`` or ``"auto"`` picks the best available backend in the order cuda
    > mps > cpu. Asking for a backend that isn't available is an error. Falling back to
    CPU without saying so could end in a benchmark of the wrong hardware.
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
    """Wait until all queued work on ``device`` has finished.

    Call this before and after every timed region. It does nothing on CPU, where work is
    already synchronous.
    """
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()
    # cpu: no-op, execution is already synchronous.


def resolve_dtype(name: str | None, device: torch.device) -> torch.dtype:
    """Resolve a dtype name for a device and reject combinations that don't work.

    fp16 on CPU is rejected. PyTorch's CPU fp16 kernels are slow and accumulate
    differently from the GPU ones, so a CPU result would say little about the GPU.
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
    """Whether timing numbers from ``device`` can go into the README."""
    return torch.device(device).type in _PUBLISHABLE_KINDS


def warn_if_not_publishable(device: torch.device | str) -> bool:
    """Print a warning if timings from ``device`` can't be published.

    Returns the flag so callers can save it in the results JSON.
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

    The benchmark uses this to detect throttling during a long Colab session.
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
    """Everything about the environment that goes into a results JSON."""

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
    """Collect environment details for a results JSON.

    ``torch_version`` is recorded and not pinned on the benchmark machine. Colab ships
    its own torch build, and reinstalling it every session isn't worth it. Pinning the
    Colab runtime image is what makes runs reproducible.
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
