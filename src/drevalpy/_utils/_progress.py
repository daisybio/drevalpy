"""Memory probe and a one-line stage logger for the report.

Report generation can die with a bare ``exit 137`` and no output, so the last line before a
SIGKILL names the stage and the memory in use, read with ``psutil`` on every platform.
"""

from __future__ import annotations

import logging

import psutil


def rss_gb() -> float:
    """Read the current resident set size of this process.

    :returns: Current RSS in GB.
    """
    return psutil.Process().memory_info().rss / 1024**3


def log_stage(logger: logging.Logger, stage: str, *, level: int = logging.INFO) -> None:
    """Log ``"<stage> | rss=<current> GB"`` through *logger*.

    :param logger: Logger to emit through.
    :param stage: Name of the stage being entered or left.
    :param level: Logging level of the record.
    """
    logger.log(level, "%s | rss=%.2f GB", stage, rss_gb())
