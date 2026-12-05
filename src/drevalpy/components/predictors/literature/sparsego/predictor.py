"""SparseGO literature predictor -- direct Predictor implementation.

``torch``, the ``SparseGONetwork`` and the ontology helpers in ``.utils`` (which
pull in ``networkx``) are imported inside the methods that need them.
``drevalpy.registry`` imports this module to register the ``sparsego`` predictor on
``import drevalpy``. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from drevalpy.components.predictors._pair_loader import concatenated_forward, pair_loader, predict_pairs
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
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from drevalpy.components.predictors.literature.sparsego.network import SparseGONetwork


_SAMPLE_VIEWS = ("gene_expression", "mutations")


def _resolve_active_view(data: PredictorInput) -> str:
    """Determine which sample block is the active ontology view.

    SparseGO supports exactly one of the blocks in ``_SAMPLE_VIEWS``.

    :param data: Input batch with sample blocks.
    :returns: Name of the active sample view.
    :raises ValueError: If zero or multiple valid views are present.
    """
    active = [name for name in _SAMPLE_VIEWS if name in data.sample.blocks]
    if len(active) != 1:
        raise ValueError(f"SparseGOPredictor requires exactly one sample block from {list(_SAMPLE_VIEWS)}")
    return active[0]


_REFERENCE = LiteratureReference(
    repo_url="https://github.com/KatynaSada/SparseGO_lightning",
    citation_doi="10.1016/j.ebiom.2023.104767",
    citation_text="SparseGO visible neural network structured by the Gene Ontology hierarchy.",
    deviations=(
        "Preserve ontology-indexed sparse connections. Align named input genes explicitly; train on "
        "training-fold features. Local fixed-epoch MSE training differs from upstream correlation-based "
        "checkpoint winners."
    ),
)


@register(
    "sparsego",
    description="SparseGO GO-structured visible neural network.",
    reference=_REFERENCE,
    license="NOASSERTION",
    accelerator=Accelerator.OPTIONAL,
)
class SparseGOPredictor(DevicePicklingMixin, Predictor):
    """SparseGO predictor consuming PredictorInput directly."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(_SAMPLE_VIEWS)
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("fingerprints")

    fixed_hyperparameters = {
        "num_neurons_per_GO": 6,
        "num_neurons_per_final_GO": 30,
        "num_neurons_drug": [100, 50, 6],
        "num_neurons_final": 12,
        "learning_rate": 0.1,
        "momentum": 0.9,
        "decay_rate": 0.002,
        "p_drop_genes": 0.15,
        "p_drop_terms": 0.15,
        "p_drop_drugs": 0.15,
        "p_drop_final": 0.0,
        "epochs": 400,
        "batch_size": 20000,
    }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize SparseGOPredictor.

        :param hyperparameters: Optional overrides for the default hyperparameters.
        """
        super().__init__(hyperparameters)
        self._model: SparseGONetwork | None = None

    def _build_network(
        self, layer_connections: list, gene2id_mapping: dict[str, int], drug_dim: int
    ) -> SparseGONetwork:
        """Construct the SparseGONetwork from the ontology metadata and the hyperparameters.

        :param layer_connections: Connections between the ontology layers.
        :param gene2id_mapping: Index of each ontology gene.
        :param drug_dim: Width of the drug fingerprint.
        :returns: The new network on this predictor's device.
        """
        from drevalpy.components.predictors.literature.sparsego.network import SparseGONetwork

        hp = self._hyperparameters
        return SparseGONetwork(
            layer_connections=layer_connections,
            num_neurons_per_go=hp["num_neurons_per_GO"],
            num_neurons_per_final_go=hp["num_neurons_per_final_GO"],
            num_neurons_drug=hp["num_neurons_drug"],
            num_neurons_final=hp["num_neurons_final"],
            drug_dim=drug_dim,
            gene2id_mapping=gene2id_mapping,
            p_drop_final=hp["p_drop_final"],
            p_drop_genes=hp["p_drop_genes"],
            p_drop_terms=hp["p_drop_terms"],
            p_drop_drugs=hp["p_drop_drugs"],
        ).to(self._device)

    def _entity_matrices(self, data: PredictorInput, active_view: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the entity-level sample and fingerprint matrices as float32.

        :param data: Batch to read the blocks from.
        :param active_view: Name of the sample block holding the ontology view.
        :returns: Tuple of ``(sample_matrix, fingerprint_matrix)``.
        """
        sample_matrix, _ = data.entity_matrix(Side.SAMPLE, active_view)
        fingerprint_matrix, _ = data.entity_matrix(Side.DRUG, "fingerprints")
        return sample_matrix.astype(np.float32, copy=False), fingerprint_matrix.astype(np.float32, copy=False)

    def _fit(self, data: PredictorInput) -> None:
        """Train SparseGO on the batch.

        :param data: Training batch with responses and sample/drug blocks.
        :raises ValueError: If ontology metadata is missing.
        """
        active_view = _resolve_active_view(data)
        annotations = data.sample.blocks[active_view].annotations
        if annotations is None or not {"layer_connections", "gene2id_mapping_ont"} <= annotations.keys():
            raise ValueError("SparseGOPredictor requires ontology metadata on its active sample block")

        sample_entity, drug_entity = self._entity_matrices(data, active_view)
        model = self._build_network(
            annotations["layer_connections"], annotations["gene2id_mapping_ont"], int(drug_entity.shape[1])
        )
        self._model = model
        loader = pair_loader(
            data, sample_entity, drug=drug_entity, batch_size=self._hyperparameters["batch_size"], shuffle=True
        )
        self._run_training(model, loader)

    def _run_training(self, model: SparseGONetwork, loader: DataLoader) -> None:
        """Run the SGD training loop with the paper's per-epoch learning-rate decay.

        :param model: The network to train.
        :param loader: Training loader over sample, drug and response tensors.
        """
        import torch
        import torch.nn as nn

        lr = self._hyperparameters["learning_rate"]
        decay_rate = self._hyperparameters["decay_rate"]
        criterion = nn.MSELoss()
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=self._hyperparameters["momentum"],
        )

        def batch_loss(loader_batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
            sample_feats, drug_feats, batch_labels = loader_batch
            batch_features = torch.cat([sample_feats, drug_feats], dim=1).to(self._device)
            return criterion(model(batch_features), batch_labels.reshape(-1, 1).to(self._device))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1 / (1 + decay_rate * epoch))
        train_for_epochs(
            model,
            FixedEpochRun(epochs=self._hyperparameters["epochs"]),
            Epoch(loader, batch_loss),
            optimizer,
            scheduler,
        )

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Predict drug response for pairs in the batch.

        :param data: Featurized pairs to score.
        :returns: Predicted response values as a 1D numpy array.
        """
        sample_entity, drug_entity = self._entity_matrices(data, _resolve_active_view(data))
        return predict_pairs(
            self._model,
            data,
            sample_entity,
            drug_entity,
            batch_size=self._hyperparameters["batch_size"],
            device=self._device,
            forward=concatenated_forward(self._model),
        )
