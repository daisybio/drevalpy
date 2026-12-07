"""Tests for the GPU utilization log, with a fake NVML."""

from __future__ import annotations

import logging
import sys
import time
import types
from collections.abc import Callable

import pytest

from drevalpy._utils import gpu_monitor as monitor
from drevalpy._utils.gpu_monitor import gpu_monitor

GIB = 1024**3


class FakeNVMLError(Exception):
    """Stands in for ``pynvml.NVMLError``."""


def fake_nvml(utilizations: dict[int, list[int]], *, fail_init: bool = False) -> types.ModuleType:
    """Return a fake ``pynvml`` with one GPU per key, reporting the listed utilizations in turn (then the last)."""
    module = types.ModuleType("pynvml")
    module.NVMLError = FakeNVMLError
    module.calls = {"init": 0, "shutdown": 0}
    reads = {index: list(values) for index, values in utilizations.items()}

    def init() -> None:
        if fail_init:
            raise FakeNVMLError("NVML Shared Library Not Found")
        module.calls["init"] += 1

    def rates(handle: int) -> types.SimpleNamespace:
        values = reads[handle]
        value = values.pop(0) if len(values) > 1 else values[0]
        return types.SimpleNamespace(gpu=value, memory=value // 2)

    module.nvmlInit = init
    module.nvmlShutdown = lambda: module.calls.__setitem__("shutdown", module.calls["shutdown"] + 1)
    module.nvmlDeviceGetCount = lambda: len(utilizations)
    module.nvmlDeviceGetHandleByIndex = lambda index: index
    module.nvmlDeviceGetUUID = lambda handle: f"GPU-{handle}aaa"
    module.nvmlDeviceGetName = lambda handle: b"NVIDIA L4"
    module.nvmlDeviceGetMemoryInfo = lambda handle: types.SimpleNamespace(total=24 * GIB, used=(handle + 1) * GIB)
    module.nvmlDeviceGetUtilizationRates = rates
    return module


@pytest.fixture
def nvml(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = fake_nvml({0: [0, 50, 100], 1: [80]})
    monkeypatch.setitem(sys.modules, "pynvml", module)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("DREVALPY_FORCE_CPU", raising=False)
    return module


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == monitor.__name__]


def test_samples_and_summarizes_every_gpu(nvml: types.ModuleType, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: sum("GPU 0: utilization" in line for line in messages(caplog)) >= 3)
    lines = messages(caplog)
    assert "GPU 0: utilization 0%, memory 1.0 of 24.0 GiB (memory bandwidth 0%)" in lines
    assert "GPU 1: utilization 80%, memory 2.0 of 24.0 GiB (memory bandwidth 40%)" in lines
    summary = next(line for line in lines if line.startswith("GPU 0 (NVIDIA L4) over"))
    assert "max 100%" in summary and "memory peak 1.0 of 24.0 GiB" in summary
    assert any(line.startswith("GPU 1 (NVIDIA L4) over") and "idle in 0%" in line for line in lines)
    assert nvml.calls == {"init": 1, "shutdown": 1}


def test_visible_devices_restrict_the_gpus(
    nvml: types.ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: bool(messages(caplog)))
    lines = messages(caplog)
    # The one visible GPU is GPU 0 of the process, as CUDA numbers it, and reports device 1's counters.
    assert lines[0] == "GPU 0: utilization 80%, memory 2.0 of 24.0 GiB (memory bandwidth 40%)"
    assert not any(line.startswith("GPU 1") for line in lines)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, [0, 1, 2]),
        ("", []),
        ("2,0", [2, 0]),
        ("0,7,1", [0]),
        ("GPU-1a,1", ["GPU-1a", 1]),
        ("-1", []),
    ],
)
def test_visible_parses_cuda_visible_devices(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: list[str | int]
) -> None:
    if value is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert monitor._visible(3) == expected


def test_a_uuid_selects_its_gpu(nvml: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1")
    nvml.nvmlInit()
    assert [stats.name for _, stats in monitor._handles(nvml)] == ["NVIDIA L4"]
    assert [handle for handle, _ in monitor._handles(nvml)] == [1]


@pytest.mark.parametrize("setup", ["interval_0", "env_interval_0", "force_cpu", "no_package", "no_driver", "no_gpu"])
def test_nothing_to_monitor_is_silent(
    setup: str, nvml: types.ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    interval = 0.01
    if setup == "interval_0":
        interval = 0
    elif setup == "env_interval_0":
        interval = None
        monkeypatch.setenv("DREVALPY_GPU_LOG_INTERVAL", "0")
    elif setup == "force_cpu":
        monkeypatch.setenv("DREVALPY_FORCE_CPU", "1")
    elif setup == "no_package":
        monkeypatch.setitem(sys.modules, "pynvml", None)
    elif setup == "no_driver":
        monkeypatch.setitem(sys.modules, "pynvml", fake_nvml({0: [1]}, fail_init=True))
    elif setup == "no_gpu":
        monkeypatch.setitem(sys.modules, "pynvml", fake_nvml({}))
    ran = False
    with caplog.at_level(logging.DEBUG, logger=monitor.__name__), gpu_monitor(interval=interval):
        ran = True
    assert ran
    assert not [line for line in messages(caplog) if line.startswith("GPU")]


def test_the_default_interval_is_a_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    from drevalpy._utils.settings import Settings

    monkeypatch.delenv("DREVALPY_GPU_LOG_INTERVAL", raising=False)
    assert Settings().gpu_log_interval == 60
    monkeypatch.setenv("DREVALPY_GPU_LOG_INTERVAL", "15")
    assert Settings().gpu_log_interval == 15


def test_an_nvml_error_while_sampling_stops_the_monitor(
    nvml: types.ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(handle: int) -> None:
        raise FakeNVMLError("GPU is lost")

    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", broken)
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: any("stopped" in line for line in messages(caplog)))
    assert "GPU monitor stopped: GPU is lost" in messages(caplog)
    assert nvml.calls["shutdown"] == 1
