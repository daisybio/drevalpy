"""Early-stopped Lightning fits shared by the neural network, DrugGNN, MOLIR and SuperFELTR.

Each of them assembled the same trainer by hand: monitor the validation loss when there
is a validation loader and the training loss otherwise, early-stop on it, checkpoint the
best epoch into a freshly randomised subdirectory. The few things that differ between them
(``save_weights_only``, accelerator level, pinned devices, whether to checkpoint at all) are
fields of :class:`LightningRun` rather than forks.

Every fit reports alike: the ``EpochReport`` callback passes each epoch to
:func:`~drevalpy.execution._training_log.log_epoch`, which writes the log line and the W&B row of
every model. Lightning's own output stays off: no logger (whose default ``lightning_logs/``
directory concurrent per-drug fits would race for), no progress bar, no model summary, and its
INFO lines ("GPU available", "``Trainer.fit`` stopped") are held back during the fit; its warnings
still show.

Their Lightning modules compute one loss per batch, the same way in training and validation;
:class:`LossSteps` gives them the two steps, so each writes only ``_loss_and_log``.

``pytorch_lightning`` is imported inside the entry point.
"""

from __future__ import annotations

import logging
import secrets
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from upath import UPath

from drevalpy._utils.accelerator import lightning_accelerator
from drevalpy._utils.torch_io import load_state_dict
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    import pytorch_lightning as pl
    import torch
    from torch.utils.data import DataLoader


#: Loggers through which Lightning prints its INFO lines.
_LIGHTNING_LOGGERS = ("pytorch_lightning", "lightning_fabric")


class LossSteps:
    """``training_step`` and ``validation_step`` of a Lightning module that logs one loss per batch.

    Listed before ``pl.LightningModule`` in the bases, so its steps replace Lightning's placeholders.
    """

    @abstractmethod
    def _loss_and_log(self, batch: Any, key: str) -> torch.Tensor:
        """Compute the loss of one batch and log it under *key*.

        :param batch: One loader batch.
        :param key: ``"train_loss"`` or ``"val_loss"``, the name early stopping monitors.
        :returns: The loss.
        """

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Compute and log the training loss of one batch.

        :param batch: One loader batch.
        :param batch_idx: Index of the batch within the epoch; unused.
        :returns: The loss to back-propagate.
        """
        return self._loss_and_log(batch, "train_loss")

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Compute and log the validation loss of one batch.

        :param batch: One loader batch.
        :param batch_idx: Index of the batch within the epoch; unused.
        :returns: The loss.
        """
        return self._loss_and_log(batch, "val_loss")


@dataclass(frozen=True)
class LightningRun:
    """Trainer settings for one early-stopped Lightning fit.

    :param max_epochs: Upper bound on training epochs.
    :param checkpoint_dir: Directory that receives a randomised ``version-<hex>`` subdirectory.
    :param patience: Epochs without improvement before early stopping.
    :param save_weights_only: Store model weights only, without optimizer state.
    :param accelerator: The component's accelerator level; ``NONE`` keeps the trainer on the CPU even when torch
        finds an accelerator (see :func:`~drevalpy._utils.accelerator.lightning_accelerator`).
    :param devices: Device count or spec, pinned by MOLIR and SuperFELTR and left to Lightning's auto-detection
        when ``None``.
    :param checkpoint: Early-stop on the monitored loss and keep the best epoch. When ``False`` neither
        callback is attached, which is the choice when there is no validation loader to monitor.
    """

    max_epochs: int
    checkpoint_dir: str | UPath
    patience: int = 5
    save_weights_only: bool = False
    accelerator: Accelerator = Accelerator.OPTIONAL
    devices: int | str | None = None
    checkpoint: bool = True


def run_lightning_fit(
    model: pl.LightningModule,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    run: LightningRun,
) -> pl.callbacks.ModelCheckpoint | None:
    """Fit *model*, early-stopping on the validation loss (or the training loss without a loader).

    :param model: The Lightning module to train.
    :param train_loader: Training loader.
    :param val_loader: Validation loader, or ``None`` to monitor the training loss.
    :param run: Trainer settings.
    :returns: The checkpoint callback holding the best epoch's path, or ``None`` when ``run.checkpoint`` is
        ``False``.
    """
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping

    from drevalpy.components.predictors._lightning_epoch_report import EpochReport

    monitor = "train_loss" if val_loader is None else "val_loss"
    checkpoint_callback = None
    callbacks: list[pl.Callback] = [EpochReport()]
    if run.checkpoint:
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=UPath(run.checkpoint_dir) / _versioned_name(),
            monitor=monitor,
            mode="min",
            save_top_k=1,
            save_weights_only=run.save_weights_only,
        )
        callbacks += [EarlyStopping(monitor=monitor, mode="min", patience=run.patience), checkpoint_callback]

    trainer_kwargs: dict[str, Any] = {}
    if run.devices is not None:
        trainer_kwargs["devices"] = run.devices

    with _lightning_info_held_back():
        trainer = pl.Trainer(
            max_epochs=run.max_epochs,
            accelerator=lightning_accelerator(run.accelerator),
            default_root_dir=str(run.checkpoint_dir),
            logger=False,
            callbacks=callbacks,
            enable_checkpointing=run.checkpoint,
            enable_model_summary=False,
            enable_progress_bar=False,
            **trainer_kwargs,
        )
        if val_loader is None:
            trainer.fit(model, train_loader)
        else:
            trainer.fit(model, train_loader, val_loader)
    return checkpoint_callback


def reload_best_weights(model: pl.LightningModule, checkpoint: pl.callbacks.ModelCheckpoint | None) -> None:
    """Load the best epoch's weights into *model*, if that epoch was checkpointed.

    :param model: The module :func:`run_lightning_fit` trained.
    :param checkpoint: Its return value; ``None`` or an empty path leaves the last epoch's weights.
    """
    if checkpoint is not None and checkpoint.best_model_path:
        model.load_state_dict(load_state_dict(checkpoint.best_model_path)["state_dict"])


@contextmanager
def _lightning_info_held_back() -> Iterator[None]:
    """Raise Lightning's loggers to WARNING for the duration of a fit, then restore them.

    :returns: A context manager; Lightning sets the loggers to INFO with a handler of their own on import.
    """  # noqa: DOC405
    loggers = [logging.getLogger(name) for name in _LIGHTNING_LOGGERS]
    levels = [lightning_logger.level for lightning_logger in loggers]
    for lightning_logger in loggers:
        lightning_logger.setLevel(max(lightning_logger.getEffectiveLevel(), logging.WARNING))
    try:
        yield
    finally:
        for lightning_logger, level in zip(loggers, levels, strict=True):
            lightning_logger.setLevel(level)


def _versioned_name() -> str:
    """Return a random subdirectory name, so concurrent fits cannot collide.

    :returns: A ``version-<hex>`` directory name.
    """
    return f"version-{secrets.token_hex(10)}"
