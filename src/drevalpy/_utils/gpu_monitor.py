"""Log how busy the GPUs are while a long command runs.

:func:`gpu_monitor` samples every visible NVIDIA GPU through NVML (the ``nvidia-ml-py`` package,
part of the ``cu126`` and ``cu132`` extras) on a background thread: every
``DREVALPY_GPU_LOG_INTERVAL`` seconds it logs each GPU's utilization and memory, and when the
command ends a summary line per GPU (mean and peak utilization, the share of idle samples and the
peak memory). NVML reads device-wide counters and opens no CUDA context, so the monitor costs no
GPU memory and sees the work of every process on the GPU, the command's worker processes included.

It does nothing, silently, when the interval is 0, when ``DREVALPY_FORCE_CPU`` is set, when
``nvidia-ml-py`` is not installed, or when NVML finds no driver or no GPU (a CPU-only machine).
``CUDA_VISIBLE_DEVICES`` restricts the GPUs to those it lists by index or UUID.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

#: Bytes per GiB, for the log lines.
_GIB = 1024**3


@dataclass
class _Stats:
    """The running statistics of one GPU."""

    index: int
    name: str
    total_memory: int
    samples: int = 0
    utilization_sum: float = 0.0
    utilization_max: int = 0
    idle: int = 0
    memory_max: int = 0

    def add(self, utilization: int, memory_used: int) -> None:
        """Record one sample.

        :param utilization: Percent of the sample period a kernel ran.
        :param memory_used: Bytes of device memory in use.
        """
        self.samples += 1
        self.utilization_sum += utilization
        self.utilization_max = max(self.utilization_max, utilization)
        self.idle += utilization == 0
        self.memory_max = max(self.memory_max, memory_used)

    def summary(self, elapsed: float, interval: float) -> str:
        """Return the summary line of the GPU.

        :param elapsed: Seconds the monitor ran.
        :param interval: Seconds between samples.
        :returns: The line, naming the GPU, the mean and peak utilization, the idle share and the peak memory.
        """
        if not self.samples:
            return f"GPU {self.index} ({self.name}): no sample in {elapsed:.0f} s"
        mean = self.utilization_sum / self.samples
        return (
            f"GPU {self.index} ({self.name}) over {elapsed / 60:.1f} min "
            f"({self.samples} samples every {interval:g} s): utilization mean {mean:.0f}%, "
            f"max {self.utilization_max}%, idle in {100 * self.idle / self.samples:.0f}% of samples; "
            f"memory peak {self.memory_max / _GIB:.1f} of {self.total_memory / _GIB:.1f} GiB"
        )


def _visible(count: int) -> list[str | int]:
    """Return the NVML indices or UUIDs of the GPUs ``CUDA_VISIBLE_DEVICES`` allows.

    :param count: GPUs NVML finds.
    :returns: Every index when the variable is unset; else its entries, as indices where they are digits and as
        UUIDs (or UUID prefixes) otherwise, stopping at the first invalid one as CUDA does.
    """
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None:
        return list(range(count))
    visible: list[str | int] = []
    for entry in (part.strip() for part in value.split(",")):
        if entry.isdigit():
            if int(entry) >= count:
                break
            visible.append(int(entry))
        elif entry.startswith(("GPU-", "MIG-")):
            visible.append(entry)
        else:
            break
    return visible


def _handles(nvml: Any) -> list[tuple[Any, _Stats]]:
    """Return a handle and empty statistics for each visible GPU.

    :param nvml: The ``pynvml`` module, initialized.
    :returns: One pair per GPU, in ``CUDA_VISIBLE_DEVICES`` order.
    """
    handles = []
    for position, device in enumerate(_visible(nvml.nvmlDeviceGetCount())):
        if isinstance(device, int):
            handle = nvml.nvmlDeviceGetHandleByIndex(device)
        else:
            matches = [
                nvml.nvmlDeviceGetHandleByIndex(i)
                for i in range(nvml.nvmlDeviceGetCount())
                if str(nvml.nvmlDeviceGetUUID(nvml.nvmlDeviceGetHandleByIndex(i))).startswith(device)
            ]
            if len(matches) != 1:
                break
            handle = matches[0]
        name = nvml.nvmlDeviceGetName(handle)
        name = name.decode() if isinstance(name, bytes) else str(name)
        handles.append((handle, _Stats(position, name, int(nvml.nvmlDeviceGetMemoryInfo(handle).total))))
    return handles


def _sample(nvml: Any, handles: list[tuple[Any, _Stats]]) -> None:
    """Read and log the counters of every GPU once.

    :param nvml: The ``pynvml`` module, initialized.
    :param handles: The GPUs and their statistics, which the sample is added to.
    """
    for handle, stats in handles:
        rates = nvml.nvmlDeviceGetUtilizationRates(handle)
        used = int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
        stats.add(int(rates.gpu), used)
        logger.info(
            "GPU %d: utilization %d%%, memory %.1f of %.1f GiB (memory bandwidth %d%%)",
            stats.index,
            rates.gpu,
            used / _GIB,
            stats.total_memory / _GIB,
            rates.memory,
        )


@contextmanager
def gpu_monitor(interval: float | None = None) -> Iterator[None]:
    """Log the utilization and memory of the visible GPUs while the block runs, and a summary after it.

    :param interval: Seconds between samples; ``None`` reads ``DREVALPY_GPU_LOG_INTERVAL`` (default 60), and 0
        turns the monitor off.
    :yields: Nothing; the block runs with the monitor sampling in the background.
    """
    from drevalpy._utils.settings import Settings

    settings = Settings()
    interval = settings.gpu_log_interval if interval is None else interval
    if interval <= 0 or settings.force_cpu:
        yield
        return
    try:
        import pynvml as nvml

        nvml.nvmlInit()
    except Exception:  # noqa: BLE001 - not installed, no driver, no GPU: nothing to monitor
        yield
        return
    try:
        handles = _handles(nvml)
    except nvml.NVMLError as error:
        logger.debug("GPU monitor disabled: %s", error)
        handles = []
    if not handles:
        nvml.nvmlShutdown()
        yield
        return

    stop = threading.Event()

    def loop() -> None:
        while True:
            try:
                _sample(nvml, handles)
            except nvml.NVMLError as error:
                logger.warning("GPU monitor stopped: %s", error)
                return
            if stop.wait(interval):
                return

    start = time.monotonic()
    thread = threading.Thread(target=loop, name="drevalpy-gpu-monitor", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=10)
        elapsed = time.monotonic() - start
        for _, stats in handles:
            logger.info(stats.summary(elapsed, interval))
        nvml.nvmlShutdown()
