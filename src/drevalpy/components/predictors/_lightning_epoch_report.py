"""The Lightning callback that reports each epoch through :func:`~drevalpy.execution._training_log.log_epoch`.

A module of its own because its base class, ``pytorch_lightning.Callback``, must exist when the
``class`` statement runs: :mod:`drevalpy.components.predictors._lightning_training` imports it
inside ``run_lightning_fit``, so importing drevalpy does not import Lightning.
"""

from __future__ import annotations

import pytorch_lightning as pl

from drevalpy.execution._training_log import log_epoch


class EpochReport(pl.Callback):
    """Report the epoch means the module logged with ``self.log``, after training and validation."""

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Report the finished epoch.

        :param trainer: The trainer; its ``callback_metrics`` hold the epoch's ``train_loss`` and ``val_loss``.
        :param pl_module: The module being trained; unused.
        """
        losses = {name: float(value) for name, value in trainer.callback_metrics.items()}
        log_epoch(trainer.current_epoch + 1, trainer.max_epochs or 0, losses)
