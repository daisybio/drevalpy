"""Training loop of one EnsembleMF member.

The loop encodes only the samples and drugs that occur in each mini-batch, keeps the
weights with the best validation error and stops after ``patience`` epochs without
improvement.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from drevalpy.components.predictors.literature._torch_training import run_epoch
from drevalpy.components.predictors.literature.ensemblemf.network import MFNet
from drevalpy.execution._training_log import log_epoch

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


@torch.no_grad()
def validation_mse(net: MFNet, data: MemberData) -> float:
    """Return the mean squared error of *net* on the validation pairs.

    :param net: Network to evaluate; switched to evaluation mode.
    :param data: Entity features and validation pairs.
    :returns: Mean squared error, or infinity when there are no validation pairs.
    """
    pairs = data.validation
    if len(pairs) == 0:
        return float("inf")
    net.eval()
    z_sample, z_drug = net.encode(data.x_sample, data.x_drug)
    prediction = net.score_pairs(z_sample[pairs.sample_idx], z_drug[pairs.drug_idx])
    return float(nn.functional.mse_loss(prediction, pairs.response).item())


def _train_epoch(net: MFNet, data: MemberData, optimizer: torch.optim.Optimizer, batch_size: int) -> float:
    """Run one shuffled pass over the training pairs.

    :param net: Network to update in place.
    :param data: Entity features and training pairs.
    :param optimizer: Optimizer stepped after every mini-batch.
    :param batch_size: Number of pairs per mini-batch.
    :returns: The mean training loss of the pass.
    """
    pairs = data.train
    loss_fn = nn.MSELoss()

    def batch_loss(idx: torch.Tensor) -> torch.Tensor:
        uniq_sample, inv_sample = torch.unique(pairs.sample_idx[idx], return_inverse=True)
        uniq_drug, inv_drug = torch.unique(pairs.drug_idx[idx], return_inverse=True)
        drug_id_emb_rows = net.drug_id_emb.weight[uniq_drug] if net.use_drug_id_embedding else None
        z_sample, z_drug = net.encode(data.x_sample[uniq_sample], data.x_drug[uniq_drug], drug_id_emb_rows)
        return loss_fn(net.score_pairs(z_sample[inv_sample], z_drug[inv_drug]), pairs.response[idx])

    perm = torch.randperm(len(pairs), device=pairs.response.device)
    batches = [perm[start : start + batch_size] for start in range(0, len(pairs), batch_size)]
    return run_epoch(net, batches, batch_loss, optimizer, max_grad_norm=MAX_GRAD_NORM)


def train_member(
    net: MFNet,
    data: MemberData,
    *,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
) -> None:
    """Train one ensemble member in place and restore its best-validation weights.

    :param net: Network to train.
    :param data: Entity features, training pairs and early-stopping pairs.
    :param learning_rate: Adam learning rate.
    :param weight_decay: Adam weight decay.
    :param batch_size: Number of pairs per mini-batch.
    :param max_epochs: Largest number of passes over the training pairs.
    :param patience: Epochs without validation improvement after which training stops.
    """
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_val, best_state, stale = float("inf"), None, 0
    for epoch in range(max_epochs):
        train_loss = _train_epoch(net, data, optimizer, batch_size)
        val_mse = validation_mse(net, data)
        losses = {"train_loss": train_loss}
        if len(data.validation) > 0:
            losses["val_loss"] = val_mse
        log_epoch(epoch + 1, max_epochs, losses)
        if val_mse < best_val - MIN_IMPROVEMENT:
            best_val, stale = val_mse, 0
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
            continue
        stale += 1
        if stale >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
