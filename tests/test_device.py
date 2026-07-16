"""Device abstraction tests.

The load-bearing claim here is not that ``resolve_device`` returns the right
string -- it is that a benchmark run on the wrong hardware *cannot quietly become
a README number*. The publishability flag is the mechanism, so it is tested like a
safety interlock rather than a convenience.
"""

from __future__ import annotations

import pytest
import torch

from specdec.device import (
    device_report,
    is_publishable,
    resolve_device,
    resolve_dtype,
    sync,
    warn_if_not_publishable,
)


def test_resolve_cpu_explicitly() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_resolve_auto_returns_available_backend() -> None:
    dev = resolve_device("auto")
    assert dev.type in ("cuda", "mps", "cpu")


def test_resolve_none_is_auto() -> None:
    assert resolve_device(None).type == resolve_device("auto").type


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("tpu")


def test_unavailable_device_raises_rather_than_downgrading() -> None:
    """An explicit request for absent hardware must fail loudly.

    Silently falling back to CPU is how a 'T4 benchmark' ends up being a CPU
    benchmark that nobody notices until the numbers are already in a README.
    """
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")
    if not torch.backends.mps.is_available():
        with pytest.raises(RuntimeError, match="MPS is not available"):
            resolve_device("mps")


def test_sync_is_a_noop_on_cpu() -> None:
    sync(torch.device("cpu"))  # must not raise
    sync("cpu")


# --------------------------------------------------------------------------
# Publishability -- the interlock
# --------------------------------------------------------------------------


def test_only_cuda_is_publishable() -> None:
    assert is_publishable("cuda")
    assert not is_publishable("mps")
    assert not is_publishable("cpu")


def test_warn_returns_false_and_warns_on_cpu() -> None:
    with pytest.warns(RuntimeWarning, match="non-publishable"):
        assert warn_if_not_publishable("cpu") is False


def test_device_report_stamps_publishable_false_on_cpu() -> None:
    """Every results JSON carries this flag; a CPU run must be tagged false."""
    report = device_report("cpu").to_dict()
    assert report["publishable"] is False
    assert report["device"] == "cpu"
    assert report["torch_version"] == torch.__version__
    # torch version is recorded, not pinned, on the benchmark machine.
    assert "python_version" in report and "platform" in report


# --------------------------------------------------------------------------
# dtype resolution
# --------------------------------------------------------------------------


def test_fp32_on_cpu() -> None:
    assert resolve_dtype("fp32", torch.device("cpu")) is torch.float32


def test_auto_dtype_is_fp32_off_cuda() -> None:
    assert resolve_dtype("auto", torch.device("cpu")) is torch.float32


def test_fp16_on_cpu_is_rejected() -> None:
    """fp16 CPU kernels differ in accumulation; refuse rather than mislead."""
    with pytest.raises(ValueError, match="fp16 on CPU"):
        resolve_dtype("fp16", torch.device("cpu"))


def test_unknown_dtype_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown dtype"):
        resolve_dtype("int4", torch.device("cpu"))
