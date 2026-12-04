"""Per-epoch training progress, reported the same way by every model.

Every training loop calls :func:`log_epoch` once per epoch: the Lightning predictors through the
callback ``run_lightning_fit`` attaches, the hand-written torch loops, the gene-expression
autoencoders, the EnsembleMF members and, through :mod:`drevalpy.plugin`, the loops of plugin
predictors. Each call writes

* one DEBUG line to the ``drevalpy`` logger, such as ``1003: epoch 3/100, train_loss 0.5123, val_loss 0.6011``
  (shown with ``drevalpy --verbose``), and
* one row to the active W&B run, such as ``{"1003/epoch": 3, "1003/train_loss": 0.5123, "1003/val_loss": 0.6011}``.

**Scopes.** Several fits share one W&B run: the per-drug fits of a single-drug model, SuperFELTR's
encoders and its regressor, the members of EnsembleMF, a featurizer's autoencoder and the predictor
after it. Each wraps itself in :func:`fit_scope`, so its curves get keys of their own and its log
lines say which fit they belong to. Scopes nest with ``/`` (``1003/autoencoder/train_loss``); a
fit without a scope logs plain ``train_loss`` and ``val_loss``.

**Worker processes.** The per-drug workers of ``run_per_drug`` see neither the parent's W&B run
nor its logging handlers. :func:`capture_worker_output` collects the rows and log records of one
drug in the worker, and :func:`replay` hands them to the parent's run and handlers, so a run with
``n_jobs`` above 1 logs what it logs with ``n_jobs=1``. A worker that opens W&B runs of its own,
as a per-drug tuning study does, logs into them directly.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from drevalpy.execution._tracking import active_run

logger = logging.getLogger(__name__)

_SCOPE: ContextVar[tuple[str, ...]] = ContextVar("drevalpy_fit_scope", default=())
_CAPTURED_ROWS: ContextVar[list[dict[str, float]] | None] = ContextVar("drevalpy_captured_rows", default=None)


@contextmanager
def fit_scope(name: str) -> Iterator[None]:
    """Name the fit that runs inside the block, in its W&B keys and its log lines.

    Entering the scope that is already innermost adds nothing, so a drug's fit that passes through
    two per-drug layers (per-drug hyperparameters, then a single-drug predictor) is named once.

    :param name: Name of the fit, such as a drug id, ``"autoencoder"`` or ``"member3"``.
    :returns: A context manager that adds *name* to the scope for the duration of the block.
    """  # noqa: DOC405
    scope = _SCOPE.get()
    token = _SCOPE.set(scope if scope[-1:] == (name,) else (*scope, name))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def log_epoch(epoch: int, max_epochs: int, losses: Mapping[str, float]) -> None:
    """Report one finished epoch to the log and to W&B.

    :param epoch: Number of the epoch, counted from 1.
    :param max_epochs: Largest number of epochs the fit may run.
    :param losses: Loss name to value, such as ``{"train_loss": 0.51, "val_loss": 0.60}``.
    """
    scope = "/".join(_SCOPE.get())
    values = {name: float(losses[name]) for name in sorted(losses)}
    if logger.isEnabledFor(logging.DEBUG):
        described = ", ".join(f"{name} {value:.4f}" for name, value in values.items())
        logger.debug("%sepoch %d/%d, %s", f"{scope}: " if scope else "", epoch, max_epochs, described)
    prefix = f"{scope}/" if scope else ""
    row = {f"{prefix}epoch": float(epoch), **{f"{prefix}{name}": value for name, value in values.items()}}
    _log_rows([row])


@dataclass
class WorkerOutput:
    """What the fit of one drug logged in a worker process, for :func:`replay` in the parent."""

    #: W&B rows, in the order they were logged; empty when the parent had no active run.
    rows: list[dict[str, float]] = field(default_factory=list)
    #: Attributes of the log records, with the message formatted and the traceback as text.
    records: list[dict[str, Any]] = field(default_factory=list)


class _RecordCollector(logging.Handler):
    """Keep the picklable state of every record the worker logs."""

    def __init__(self, records: list[dict[str, Any]], level: int) -> None:
        """Collect into *records*.

        :param records: List the record states are appended to.
        :param level: Lowest level collected: the effective level of the parent's ``drevalpy`` logger.
        """
        super().__init__(level)
        self.records = records

    def emit(self, record: logging.LogRecord) -> None:
        """Store *record* with its message formatted and its traceback as text.

        :param record: The record to keep.
        """
        state = dict(record.__dict__)
        if record.exc_info:
            state["exc_text"] = logging.Formatter().formatException(record.exc_info)
        state.update(msg=record.getMessage(), args=None, exc_info=None)
        self.records.append(state)


@contextmanager
def capture_worker_output(*, rows: bool, level: int) -> Iterator[WorkerOutput]:
    """Collect what the block logs in a worker process.

    :param rows: Whether to keep the W&B rows: ``True`` when the parent has an active run.
    :param level: Lowest log level to keep: the effective level of the parent's ``drevalpy`` logger.
    :yields: The :class:`WorkerOutput` the block fills.
    """
    output = WorkerOutput()
    package_logger = logging.getLogger("drevalpy")
    handler = _RecordCollector(output.records, level)
    saved = package_logger.level, package_logger.propagate
    package_logger.addHandler(handler)
    package_logger.setLevel(level)
    package_logger.propagate = False
    token = _CAPTURED_ROWS.set(output.rows if rows else None)
    try:
        yield output
    finally:
        _CAPTURED_ROWS.reset(token)
        package_logger.removeHandler(handler)
        package_logger.level, package_logger.propagate = saved


def replay(output: WorkerOutput) -> None:
    """Hand what a worker captured to the handlers and the W&B run of this process.

    :param output: What :func:`capture_worker_output` collected.
    """
    for state in output.records:
        record = logging.makeLogRecord(state)
        target = logging.getLogger(record.name)
        if target.isEnabledFor(record.levelno):
            target.handle(record)
    _log_rows(output.rows)


def _log_rows(rows: list[dict[str, float]]) -> None:
    """Log *rows* to the active W&B run, or keep them for the parent in a capturing worker.

    :param rows: W&B rows, each one ``wandb.log`` call.
    """
    if not rows:
        return
    if active_run() is not None:
        for row in rows:
            sys.modules["wandb"].log(row)
        return
    captured = _CAPTURED_ROWS.get()
    if captured is not None:
        captured.extend(rows)
