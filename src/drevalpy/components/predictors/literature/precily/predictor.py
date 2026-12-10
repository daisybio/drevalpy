"""Precily block literature predictor.

``torch`` and ``.model_utils`` are imported inside the methods that need them.
``drevalpy.registry`` imports this module to register the ``precily`` predictor on
``import drevalpy``, so a module-scope ``import torch`` put ~0.35s on the startup
path of every CLI invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from drevalpy.components.predictors._pair_loader import (
    concatenated_forward,
    declared_blocks,
    pair_loader,
    predict_pairs,
)
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.literature._torch_training import (
    DevicePicklingMixin,
    Epoch,
    FixedEpochRun,
    train_for_epochs,
)
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    import torch

    from .model_utils import PrecilyNetwork


_REFERENCE = LiteratureReference(
    repo_url="https://github.com/SmritiChawla/Precily",
    citation_doi="10.1038/s41467-022-33291-z",
    citation_text="Precily pathway and SMILESVec drug response model.",
    deviations=(
        "Learning rate (1e-3, 1e-4, 1e-5) and dropout (0.1 to 0.5) are tuned on the published grid, which "
        "restores the dimensions DrEvalPy 1.7.0 tuned and 2.0 had dropped. "
        "Hidden widths match the published pathways Model1 checkpoint. Use one regressor instead of the "
        "five-model ensemble, fold-specific GSVA and configurable drug features; PyTorch "
        "initialization/optimizer defaults differ from Keras."
    ),
)


@register(
    "precily",
    description="Precily pathway + SMILESVec model.",
    reference=_REFERENCE,
    license="NOASSERTION",
    accelerator=Accelerator.OPTIONAL,
)
class PrecilyPredictor(DevicePicklingMixin, Predictor):
    """Registered Precily predictor consuming PredictorInput directly."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("pathways")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("smilesvec")

    fixed_hyperparameters = {
        "epochs": 50,
        "batch_size": 128,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed budget and the published grid of the learning rate and dropout.

        The published Keras Tuner script (``Fig1/Fig1c/Fig1c_Precily_pathways/Precily_pathways.py``) searches the
        learning rate over 1e-3, 1e-4 and 1e-5 and the dropout from 0.1 to 0.5 in steps of 0.1, with default 0.1;
        DrEvalPy 1.7.0 kept {1e-3, 1e-5} and {0.1, 0.3}. The published script also searches the number and the
        width of the hidden layers, which are fixed here to the published Model1 widths. Batch size 128 and 50
        epochs are the published final fit.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "learning_rate": {"type": "categorical", "choices": [1e-3, 1e-4, 1e-5], "default": 1e-3},
            "dropout": {"type": "categorical", "choices": [0.1, 0.2, 0.3, 0.4, 0.5], "default": 0.1},
        }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the Precily predictor.

        :param hyperparameters: Optional hyperparameter overrides.
        """
        super().__init__(hyperparameters)
        self._model: PrecilyNetwork | None = None

    def _build_model(self, input_dim: int, dropout: float) -> PrecilyNetwork:
        """Construct the Precily network on the target device.

        :param input_dim: Concatenated pathway plus drug feature width.
        :param dropout: Dropout probability between hidden layers.
        :returns: Initialized network.
        """
        from .model_utils import PrecilyNetwork

        return PrecilyNetwork(input_dim=input_dim, dropout=dropout).to(self._device)

    def _fit(self, data: PredictorInput) -> None:
        """Train the Precily model on the batch.

        :param data: Training batch with pathways and smilesvec blocks.
        """
        import torch.nn as nn
        import torch.optim as optim

        pathway_entity, drug_entity = declared_blocks(self, data)
        model = self._build_model(
            pathway_entity.shape[1] + drug_entity.shape[1],
            self._hyperparameters["dropout"],
        )
        self._model = model

        train_loader = pair_loader(
            data, pathway_entity, drug=drug_entity, batch_size=self._hyperparameters["batch_size"], shuffle=True
        )

        loss_func = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self._hyperparameters["learning_rate"])

        forward = concatenated_forward(model)

        def batch_loss(loader_batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
            *inputs, targets = (tensor.to(self._device) for tensor in loader_batch)
            return loss_func(forward(*inputs), targets)

        train_for_epochs(
            model,
            FixedEpochRun(epochs=self._hyperparameters["epochs"]),
            Epoch(train_loader, batch_loss),
            optimizer,
        )

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Run Precily inference on the given batch.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        pathway_entity, drug_entity = declared_blocks(self, data)
        return predict_pairs(
            self._model,
            data,
            pathway_entity,
            drug_entity,
            batch_size=self._hyperparameters["batch_size"],
            device=self._device,
            forward=concatenated_forward(self._model),
        )
