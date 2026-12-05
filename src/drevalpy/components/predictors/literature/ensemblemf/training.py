"""Training of one EnsembleMF member on the shared early-stopping loop.

Each mini-batch encodes only the samples and drugs that occur in it, and the pairs are reshuffled
every epoch. :func:`~drevalpy.components.predictors.literature._torch_training.train_with_early_stopping`
scores the whole validation set as one batch each epoch, keeps the weights with the best validation
error, counts an epoch as an improvement only when the error drops by more than
:data:`MIN_IMPROVEMENT`, clips gradients to :data:`MAX_GRAD_NORM` and stops after ``patience``
epochs without improvement.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from upath import UPath

from drevalpy.components.predictors.literature._torch_training import (
    EarlyStoppingRun,
    Epoch,
    train_with_early_stopping,
)
from drevalpy.components.predictors.literature.ensemblemf.network import MFNet

#: Smallest validation improvement that resets the patience counter.
MIN_IMPROVEMENT = 1e-6
#: Largest gradient norm kept by the clipping step.
MAX_GRAD_NORM = 5.0


@dataclass(frozen=True)
class PairTensors:
    """Training or validation pairs as row indices into the entity feature matrices."""

    sample_idx: torch.Tensor
    drug_idx: torch.Tensor
    response: torch.Tensor

    def __len__(self) -> int:
        """Return the number of pairs."""
        return len(self.response)


@dataclass(frozen=True)
class MemberData:
    """Everything one member trains on."""

    x_sample: torch.Tensor
    x_drug: torch.Tensor
    train: PairTensors
    validation: PairTensors


def validation_loss(net: MFNet, data: MemberData) -> torch.Tensor:
    """Return the mean squared error of *net* on the validation pairs, encoding every entity once.

    :param net: Network to evaluate.
    :param data: Entity features and validation pairs.
    :returns: Scalar loss tensor.
    """
    pairs = data.validation
    z_sample, z_drug = net.encode(data.x_sample, data.x_drug)
    prediction = net.score_pairs(z_sample[pairs.sample_idx], z_drug[pairs.drug_idx])
    return nn.functional.mse_loss(prediction, pairs.response)


@dataclass(frozen=True)
class _ShuffledBatches:
    """Mini-batches of training-pair positions, in a fresh random order on every pass."""

    n_pairs: int
    batch_size: int
    device: torch.device

    def __iter__(self) -> Iterator[torch.Tensor]:
        """Yield the positions of each mini-batch of one shuffled pass.

        :yields: Positions into the training pairs.
        """
        perm = torch.randperm(self.n_pairs, device=self.device)
        for start in range(0, self.n_pairs, self.batch_size):
            yield perm[start : start + self.batch_size]


def _training_epoch(net: MFNet, data: MemberData, batch_size: int) -> Epoch:
    """Build the training epoch: shuffled mini-batches that encode only the entities they contain.

    :param net: Network being trained.
    :param data: Entity features and training pairs.
    :param batch_size: Number of pairs per mini-batch.
    :returns: Loader and batch loss of one training pass.
    """
    pairs = data.train
    loss_fn = nn.MSELoss()

    def batch_loss(idx: torch.Tensor) -> torch.Tensor:
        uniq_sample, inv_sample = torch.unique(pairs.sample_idx[idx], return_inverse=True)
        uniq_drug, inv_drug = torch.unique(pairs.drug_idx[idx], return_inverse=True)
        drug_id_emb_rows = net.drug_id_emb.weight[uniq_drug] if net.use_drug_id_embedding else None
        z_sample, z_drug = net.encode(data.x_sample[uniq_sample], data.x_drug[uniq_drug], drug_id_emb_rows)
        return loss_fn(net.score_pairs(z_sample[inv_sample], z_drug[inv_drug]), pairs.response[idx])

    return Epoch(_ShuffledBatches(len(pairs), batch_size, pairs.response.device), batch_loss)


def train_member(
    net: MFNet,
    data: MemberData,
    *,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    checkpoint_dir: str | UPath,
) -> None:
    """Train one ensemble member in place and restore its best-validation weights.

    :param net: Network to train.
    :param data: Entity features, training pairs and early-stopping pairs.
    :param learning_rate: Adam learning rate.
    :param weight_decay: Adam weight decay.
    :param batch_size: Number of pairs per mini-batch.
    :param max_epochs: Largest number of passes over the training pairs.
    :param patience: Epochs without validation improvement after which training stops.
    :param checkpoint_dir: Directory the best weights are written to while training.
    """
    train_with_early_stopping(
        net,
        EarlyStoppingRun(
            epochs=max_epochs,
            patience=patience,
            checkpoint_dir=checkpoint_dir,
            model_name="EnsembleMF",
            min_improvement=MIN_IMPROVEMENT,
        ),
        _training_epoch(net, data, batch_size),
        Epoch([None], lambda _: validation_loss(net, data)),
        torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=weight_decay),
        data.x_sample.device,
        max_grad_norm=MAX_GRAD_NORM,
    )
