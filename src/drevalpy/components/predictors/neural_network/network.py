"""Lightning network used by the dense neural-network predictor."""

from __future__ import annotations

from collections.abc import Sequence

import pytorch_lightning as pl
import torch
from torch import nn

from drevalpy.components.predictors._lightning_training import LossSteps
from drevalpy.components.predictors._pair_loader import concatenated_forward


class FeedForwardNetwork(LossSteps, pl.LightningModule):
    """Feed-forward regression network with batch normalization and dropout."""

    def __init__(self, input_dim: int, units_per_layer: Sequence[int], dropout_prob: float) -> None:
        """Initialize instance state.

        :param input_dim: Width of the concatenated feature rows.
        :param units_per_layer: Widths of the hidden layers.
        :param dropout_prob: Dropout probability after each batch-normalized layer.
        """
        super().__init__()
        self.save_hyperparameters()

        self.loss = nn.MSELoss()
        self.fully_connected_layers = nn.ModuleList()
        self.batch_norm_layers = nn.ModuleList()

        self.fully_connected_layers.append(nn.Linear(input_dim, units_per_layer[0]))
        self.batch_norm_layers.append(nn.BatchNorm1d(units_per_layer[0]))
        for index in range(1, len(units_per_layer)):
            self.fully_connected_layers.append(nn.Linear(units_per_layer[index - 1], units_per_layer[index]))
            self.batch_norm_layers.append(nn.BatchNorm1d(units_per_layer[index]))
        self.fully_connected_layers.append(nn.Linear(units_per_layer[-1], 1))
        self.dropout_layer = nn.Dropout(p=dropout_prob)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict responses from a batch of concatenated feature rows.

        :param features: Concatenated sample and drug features of shape [batch, input_dim].
        :returns: Predicted responses of shape [batch].
        """
        hidden = features
        for index in range(len(self.fully_connected_layers) - 2):
            hidden = self.fully_connected_layers[index](hidden)
            hidden = self.batch_norm_layers[index](hidden)
            hidden = self.dropout_layer(hidden)
            hidden = torch.relu(hidden)
        hidden = torch.relu(self.fully_connected_layers[-2](hidden))
        return self.fully_connected_layers[-1](hidden).squeeze(dim=-1)

    def _loss_and_log(self, batch: Sequence[torch.Tensor], key: str) -> torch.Tensor:
        """Compute the MSE loss of one batch and log its epoch mean under *key*.

        :param batch: ``(*feature_tensors, response)``; the number of feature tensors depends on how many entity
            blocks are present (sample only, or sample and drug).
        :param key: ``"train_loss"`` or ``"val_loss"``.
        :returns: The MSE loss.
        """
        *features, response = batch
        loss = self.loss(concatenated_forward(self)(*features), response)
        self.log(key, loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Build the Adam optimizer used by the original predictor.

        :returns: An Adam optimizer over all parameters, with default settings.
        """
        return torch.optim.Adam(self.parameters())
