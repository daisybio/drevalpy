"""PharmaFormer block literature predictor.

``torch`` and ``.model_utils`` are imported inside the functions that need them.
``drevalpy.registry`` imports this module to register the ``pharmaFormer``
predictor on ``import drevalpy``, so a module-scope ``import torch`` put ~0.35s on
the startup path of every CLI invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from drevalpy.components.predictors._pair_loader import declared_blocks, pair_loader, predict_pairs
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.literature._torch_training import (
    DevicePicklingMixin,
    EarlyStoppingRun,
    Epoch,
    train_with_early_stopping,
)
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from .model_utils import CombinedModel


def _build_combined_model(
    gene_input_size: int, hyperparameters: dict[str, Any], device: torch.device, smiles_input_size: int = 128
) -> CombinedModel:
    """Construct the combined PharmaFormer network on *device*.

    :param gene_input_size: Width of the gene expression block.
    :param smiles_input_size: Width of the BPE SMILES block, the ``bpePharmaformer`` featurizer's ``max_length``.
    :param hyperparameters: Hyperparameters holding the architecture keys.
    :param device: Device the network is moved to.
    :returns: Initialized network.
    """
    from .model_utils import CombinedModel

    return CombinedModel(
        gene_input_size=gene_input_size,
        gene_hidden_size=hyperparameters["gene_hidden_size"],
        drug_hidden_size=hyperparameters["drug_hidden_size"],
        feature_dim=hyperparameters["feature_dim"],
        nhead=hyperparameters["nhead"],
        num_layers=hyperparameters["num_layers"],
        dim_feedforward=hyperparameters["dim_feedforward"],
        dropout=hyperparameters["dropout"],
        smiles_input_size=smiles_input_size,
    ).to(device)


_REFERENCE = LiteratureReference(
    repo_url="https://github.com/zhouyuru1205/PharmaFormer",
    citation_doi="10.1038/s41698-025-01082-6",
    citation_text="PharmaFormer integrates gene expression and compound views via a transformer encoder.",
    deviations=(
        "Learning rate (3e-6 to 3e-5, log), dropout (0 to 0.3) and batch size (64, 128, 256) are tuned: our "
        "addition, the published script has no search; its 1e-5, 0.1 and 128 are the defaults. "
        "Architecture follows upstream pretrain.py, not its extra-dropout finetuning variant. Scale "
        "dataset-provided expression without an additional log2 transform, learn fold-specific BPE, "
        "and stop on disjoint validation instead of training loss."
    ),
)


@register(
    "pharmaFormer",
    description="PharmaFormer landmark genes + BPE PharmaFormer model.",
    reference=_REFERENCE,
    license="Apache-2.0",
    accelerator=Accelerator.OPTIONAL,
)
class PharmaFormerPredictor(DevicePicklingMixin, Predictor):
    """Registered PharmaFormer predictor consuming PredictorInput directly."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("gene_expression")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("bpe_smiles")
    requires_early_stopping: ClassVar[bool] = True

    fixed_hyperparameters = {
        "gene_hidden_size": 8192,
        "drug_hidden_size": 256,
        "feature_dim": 128,
        "nhead": 8,
        "num_layers": 3,
        "dim_feedforward": 2048,
        "epochs": 100,
        "patience": 10,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed architecture and budget and the three training knobs.

        The published pre-training script (``pretrain.py``) has no search; the three entries are our addition.
        Learning rate 1e-5, batch size 128 and dropout 0.1 are its values and the defaults.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "lr": {"type": "float", "low": 3e-6, "high": 3e-5, "log": True, "default": 1e-5},
            "dropout": {"type": "float", "low": 0.0, "high": 0.3, "default": 0.1},
            "batch_size": {"type": "pow2", "low": 6, "high": 8, "default": 128},
        }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the PharmaFormer predictor.

        :param hyperparameters: Optional hyperparameter overrides.
        """
        super().__init__(hyperparameters)
        self._model: CombinedModel | None = None

    def _build_loaders(self, data: PredictorInput) -> tuple[DataLoader, DataLoader]:
        """Build the training and early-stopping loaders.

        :param data: Training batch; ``fit`` guarantees it early-stopping pairs.
        :returns: Tuple of ``(train_loader, val_loader)``.
        """
        stopping = cast("PredictorInput", data.stopping)
        gene_entity, drug_entity = declared_blocks(self, data)
        batch_size = self._hyperparameters["batch_size"]

        train_loader = pair_loader(data, gene_entity, drug=drug_entity, batch_size=batch_size, shuffle=True)
        val_loader = pair_loader(stopping, gene_entity, drug=drug_entity, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    def _fit(self, data: PredictorInput) -> None:
        """Train the PharmaFormer model with early stopping.

        :param data: Training batch with gene_expression and bpe_smiles blocks.
        """
        import torch.nn as nn
        import torch.optim as optim

        train_loader, val_loader = self._build_loaders(data)

        gene_entity, drug_entity = declared_blocks(self, data)
        model = _build_combined_model(
            gene_entity.shape[1], self._hyperparameters, self._device, smiles_input_size=drug_entity.shape[1]
        )
        self._model = model

        loss_func = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self._hyperparameters["lr"])

        def batch_loss(loader_batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
            gene_inputs, smiles_inputs, targets = (tensor.to(self._device) for tensor in loader_batch)
            return loss_func(model(gene_inputs, smiles_inputs).squeeze(), targets)

        train_with_early_stopping(
            model,
            EarlyStoppingRun(
                epochs=self._hyperparameters["epochs"],
                patience=self._hyperparameters["patience"],
                checkpoint_dir=data.training_context.checkpoint_dir,
                model_name="PharmaFormer",
            ),
            Epoch(train_loader, batch_loss),
            Epoch(val_loader, batch_loss),
            optimizer,
            self._device,
        )

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Run PharmaFormer inference on the given batch.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        gene_entity, drug_entity = declared_blocks(self, data)
        return predict_pairs(
            self._model,
            data,
            gene_entity,
            drug_entity,
            batch_size=self._hyperparameters["batch_size"],
            device=self._device,
        )
