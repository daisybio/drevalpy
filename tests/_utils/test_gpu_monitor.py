"""Tests for the accelerator utilization log, on torch's backend-agnostic API with the backend faked."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import pytest

from drevalpy._utils import gpu_monitor as monitor
from drevalpy._utils.gpu_monitor import gpu_monitor

torch = pytest.importorskip("torch")

GIB = 1024**3


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == monitor.__name__]


def fake_backend(
    monkeypatch: pytest.MonkeyPatch,
    kind: str = "cuda",
    count: int = 2,
    utilizations: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    """Make torch report *count* devices of *kind*, with device ``i`` using ``i + 1`` GiB of 24.

    :returns: ``calls``, which counts the memory queries.
    """
    monkeypatch.delenv("DREVALPY_FORCE_CPU", raising=False)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args, **kwargs: torch.device(kind))
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: count)
    calls = {"memory": 0}

    def memory_info(index: int) -> tuple[int, int]:
        calls["memory"] += 1
        return (24 - (index + 1)) * GIB, 24 * GIB

    monkeypatch.setattr(torch.accelerator, "get_memory_info", memory_info)
    reads = {index: list(values) for index, values in (utilizations or {0: [0, 50, 100], 1: [80]}).items()}

    def utilization(index: int) -> float:
        values = reads[index]
        return values.pop(0) if len(values) > 1 else values[0]

    backend = getattr(torch, kind)
    monkeypatch.setattr(backend, "utilization", utilization, raising=False)
    monkeypatch.setattr(backend, "get_device_name", lambda index: "NVIDIA L4", raising=False)
    return calls


def test_samples_and_summarizes_every_device(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    calls = fake_backend(monkeypatch)
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: sum(line.startswith("GPU 0:") for line in messages(caplog)) >= 3)
    lines = messages(caplog)
    assert "GPU 0: utilization 0%, memory 1.0 of 24.0 GiB" in lines
    assert "GPU 1: utilization 80%, memory 2.0 of 24.0 GiB" in lines
    summary = next(line for line in lines if line.startswith("GPU 0 (NVIDIA L4) over"))
    assert "max 100%" in summary and "memory peak 1.0 of 24.0 GiB" in summary and "idle in 33% of samples" in summary
    assert any(line.startswith("GPU 1 (NVIDIA L4) over") and "idle in 0%" in line for line in lines)
    assert calls["memory"] >= 2 + 3 * 2  # one query per device to start, then one per sample


def test_a_failing_utilization_reading_leaves_memory_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake_backend(monkeypatch)

    def missing(index: int) -> float:
        raise ModuleNotFoundError("pynvml does not seem to be installed")

    monkeypatch.setattr(torch.cuda, "utilization", missing)
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: sum(line.startswith("GPU 0:") for line in messages(caplog)) >= 3)
    lines = messages(caplog)
    assert "GPU 0: memory 1.0 of 24.0 GiB" in lines
    reasons = [line for line in lines if "utilization is not available" in line]
    assert len(reasons) == 1 and "pynvml does not seem to be installed" in reasons[0]
    assert any(line.startswith("GPU 0 (NVIDIA L4) over") and line.endswith("no utilization reading") for line in lines)


def test_a_backend_without_a_utilization_function_logs_memory(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake_backend(monkeypatch, kind="mps", count=1)
    monkeypatch.delattr(torch.mps, "utilization", raising=False)
    monkeypatch.delattr(torch.mps, "get_device_name", raising=False)
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: any(line.startswith("GPU 0:") for line in messages(caplog)))
    lines = messages(caplog)
    assert "torch.mps has no utilization reading; logging memory only" in lines
    assert "GPU 0: memory 1.0 of 24.0 GiB" in lines
    assert any(line.startswith("GPU 0 (mps) over") for line in lines)  # no name from torch: the backend's


@pytest.mark.parametrize(
    "setup", ["interval_0", "env_interval_0", "force_cpu", "no_accelerator", "no_device", "broken_driver"]
)
def test_nothing_to_monitor_is_silent(
    setup: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = fake_backend(monkeypatch)
    interval: float | None = 0.01
    if setup == "interval_0":
        interval = 0
    elif setup == "env_interval_0":
        interval = None
        monkeypatch.setenv("DREVALPY_GPU_LOG_INTERVAL", "0")
    elif setup == "force_cpu":
        monkeypatch.setenv("DREVALPY_FORCE_CPU", "1")
    elif setup == "no_accelerator":
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    elif setup == "no_device":
        monkeypatch.setattr(torch.accelerator, "device_count", lambda: 0)
    elif setup == "broken_driver":

        def broken() -> int:
            raise RuntimeError("driver/library version mismatch")

        monkeypatch.setattr(torch.accelerator, "device_count", broken)
    ran = False
    with caplog.at_level(logging.DEBUG, logger=monitor.__name__), gpu_monitor(interval=interval):
        ran = True
    assert ran
    assert not [line for line in messages(caplog) if re.match(r"GPU \d", line)]
    assert calls["memory"] == 0


def test_the_default_interval_is_a_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    from drevalpy._utils.settings import Settings

    monkeypatch.delenv("DREVALPY_GPU_LOG_INTERVAL", raising=False)
    assert Settings().gpu_log_interval == 60
    monkeypatch.setenv("DREVALPY_GPU_LOG_INTERVAL", "15")
    assert Settings().gpu_log_interval == 15


def test_an_error_while_sampling_stops_the_monitor_not_the_command(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = fake_backend(monkeypatch, count=1)
    healthy = torch.accelerator.get_memory_info

    def failing(index: int) -> tuple[int, int]:
        if calls["memory"] >= 3:
            raise RuntimeError("GPU is lost")
        return healthy(index)

    monkeypatch.setattr(torch.accelerator, "get_memory_info", failing)
    finished = False
    with caplog.at_level(logging.INFO, logger=monitor.__name__), gpu_monitor(interval=0.01):
        wait_until(lambda: any("stopped" in line for line in messages(caplog)))
        finished = True
    assert finished
    assert "GPU monitor stopped: GPU is lost" in messages(caplog)
