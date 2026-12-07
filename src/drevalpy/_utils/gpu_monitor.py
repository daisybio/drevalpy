"""Log how busy the accelerators are while a long command runs.

:func:`gpu_monitor` samples every visible accelerator on a background thread through torch, so it is
not tied to one vendor: every ``DREVALPY_GPU_LOG_INTERVAL`` seconds it logs each device's utilization
and memory, and when the command ends a summary per device (mean and peak utilization, the share of
idle samples, the peak memory).

- **Memory** comes from :func:`torch.accelerator.get_memory_info`, which every torch backend with an
  accelerator API answers (CUDA, ROCm, XPU, MPS, MTIA). It is device-wide: it counts every process on
  the device, the command's worker processes included.
- **Utilization** comes from the backend's own ``torch.<backend>.utilization``, where torch has one:
  ``torch.cuda`` (NVIDIA through ``nvidia-ml-py``, AMD through ``amdsmi``) and ``torch.xpu`` (Intel
  through ``pyzes``). The vendor library is torch's optional dependency, not drevalpy's, apart from
  ``nvidia-ml-py`` in the ``cu126`` and ``cu132`` extras. Where torch has no such function (MPS) or its
  library is missing, only memory is logged, and the log says why once.

Device numbers are torch's, so ``CUDA_VISIBLE_DEVICES``, ``HIP_VISIBLE_DEVICES`` and ``ZE_AFFINITY_MASK``
apply as they do to the command itself. The monitor does nothing, silently, when the interval is 0, when
``DREVALPY_FORCE_CPU`` is set, when torch is not installed or when it finds no accelerator.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

#: Bytes per GiB, for the log lines.
_GIB = 1024**3


@dataclass
class _Stats:
    """The running statistics of one device."""

    index: int
    name: str
    total_memory: int
    samples: int = 0
    utilization_samples: int = 0
    utilization_sum: float = 0.0
    utilization_max: float = 0.0
    idle: int = 0
    memory_max: int = 0

    def add(self, utilization: float | None, memory_used: int) -> None:
        """Record one sample.

        :param utilization: Percent of the sample period a kernel ran, or ``None`` when the backend has no reading.
        :param memory_used: Bytes of device memory in use.
        """
        self.samples += 1
        self.memory_max = max(self.memory_max, memory_used)
        if utilization is not None:
            self.utilization_samples += 1
            self.utilization_sum += utilization
            self.utilization_max = max(self.utilization_max, utilization)
            self.idle += utilization == 0

    def summary(self, elapsed: float, interval: float) -> str:
        """Return the summary line of the device.

        :param elapsed: Seconds the monitor ran.
        :param interval: Seconds between samples.
        :returns: The line, naming the device, the mean and peak utilization (when read), the idle share and the
            peak memory.
        """
        head = (
            f"GPU {self.index} ({self.name}) over {elapsed / 60:.1f} min ({self.samples} samples every {interval:g} s)"
        )
        memory = f"memory peak {self.memory_max / _GIB:.1f} of {self.total_memory / _GIB:.1f} GiB"
        if not self.utilization_samples:
            return f"{head}: {memory}; no utilization reading"
        mean = self.utilization_sum / self.utilization_samples
        idle = 100 * self.idle / self.utilization_samples
        reading = f"utilization mean {mean:.0f}%, max {self.utilization_max:.0f}%, idle in {idle:.0f}% of samples"
        return f"{head}: {reading}; {memory}"


class _Probe:
    """Reads the counters of the current torch accelerator."""

    def __init__(self, torch: ModuleType, kind: str) -> None:
        """Bind the probe to a backend.

        :param torch: The ``torch`` module.
        :param kind: The accelerator's device type, such as ``cuda``, ``xpu`` or ``mps``.
        """
        self.torch = torch
        self.kind = kind
        self.backend: Any = getattr(torch, kind, None)
        self._utilization = getattr(self.backend, "utilization", None)
        if self._utilization is None:
            logger.info("torch.%s has no utilization reading; logging memory only", kind)

    def name(self, index: int) -> str:
        """Return the device's name, or its backend when torch cannot tell.

        :param index: Device index, as torch numbers the visible devices.
        :returns: The name.
        """
        try:
            return str(self.backend.get_device_name(index))
        except Exception:  # noqa: BLE001 - a missing name must not stop the monitor
            return self.kind

    def memory(self, index: int) -> tuple[int, int]:
        """Return the used and total memory of a device.

        :param index: Device index.
        :returns: Used and total bytes; used counts every process on the device.
        """
        free, total = self.torch.accelerator.get_memory_info(index)
        return int(total - free), int(total)

    def utilization(self, index: int) -> float | None:
        """Read the utilization of a device.

        :param index: Device index.
        :returns: Percent, or ``None`` when the backend has no reading; the first failure is logged and ends the
            attempts, as the cause (a missing vendor library, a missing privilege) does not go away.
        """
        if self._utilization is None:
            return None
        try:
            return float(self._utilization(index))
        except Exception as error:  # noqa: BLE001 - the vendor library's own errors are unrelated to ours
            logger.info("torch.%s.utilization is not available (%s); logging memory only", self.kind, error)
            self._utilization = None
            return None


def _start_probe() -> tuple[_Probe, list[_Stats]] | None:
    """Find the accelerator and the statistics of its visible devices.

    :returns: The probe and one statistics object per device, or ``None`` when there is nothing to monitor.
    """
    from drevalpy._utils.accelerator import accelerator_available

    try:
        if not accelerator_available():
            return None
        import torch

        device = torch.accelerator.current_accelerator()
        count = torch.accelerator.device_count()
    except Exception as error:  # noqa: BLE001 - no torch, or a broken driver: nothing to monitor
        logger.debug("GPU monitor disabled: %s", error)
        return None
    if device is None or count < 1:
        return None
    probe = _Probe(torch, device.type)
    try:
        stats = [_Stats(i, probe.name(i), probe.memory(i)[1]) for i in range(count)]
    except Exception as error:  # noqa: BLE001 - the backend has no memory query
        logger.debug("GPU monitor disabled: %s", error)
        return None
    return probe, stats


class _Sampler:
    """Samples every device on a background thread until stopped."""

    def __init__(self, probe: _Probe, devices: list[_Stats], interval: float) -> None:
        """Prepare the thread; :meth:`start` starts it.

        :param probe: Reads the counters.
        :param devices: The statistics of each device, which the samples are added to.
        :param interval: Seconds between samples.
        """
        self.probe = probe
        self.devices = devices
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="drevalpy-gpu-monitor", daemon=True)

    def start(self) -> None:
        """Start sampling."""
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling and wait for the thread."""
        self._stop.set()
        self._thread.join(timeout=10)

    def _sample(self) -> None:
        """Read and log every device once."""
        for stats in self.devices:
            utilization = self.probe.utilization(stats.index)
            used, _ = self.probe.memory(stats.index)
            stats.add(utilization, used)
            reading = "" if utilization is None else f"utilization {utilization:.0f}%, "
            logger.info(
                "GPU %d: %smemory %.1f of %.1f GiB", stats.index, reading, used / _GIB, stats.total_memory / _GIB
            )

    def _loop(self) -> None:
        """Sample until stopped; an error ends the monitor, never the command."""
        while True:
            try:
                self._sample()
            except Exception as error:  # noqa: BLE001 - a monitor must never take the command down
                logger.warning("GPU monitor stopped: %s", error)
                return
            if self._stop.wait(self.interval):
                return


@contextmanager
def gpu_monitor(interval: float | None = None) -> Iterator[None]:
    """Log the utilization and memory of the accelerators while the block runs, and a summary after it.

    :param interval: Seconds between samples; ``None`` reads ``DREVALPY_GPU_LOG_INTERVAL`` (default 60), and 0
        turns the monitor off.
    :yields: Nothing; the block runs with the monitor sampling in the background.
    """
    from drevalpy._utils.settings import Settings

    interval = Settings().gpu_log_interval if interval is None else interval
    started = _start_probe() if interval > 0 else None
    if started is None:
        yield
        return
    probe, devices = started
    sampler = _Sampler(probe, devices, interval)
    start = time.monotonic()
    sampler.start()
    try:
        yield
    finally:
        sampler.stop()
        elapsed = time.monotonic() - start
        for stats in devices:
            logger.info(stats.summary(elapsed, interval))
