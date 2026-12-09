"""DIPK predictor consuming PredictorInput directly.

``torch`` is imported inside the methods that use it, and the DIPK network comes
from ``.model_utils`` only when a model is actually built. ``drevalpy.registry``
imports this module to register the ``dipk`` predictor on ``import drevalpy``, so
a module-scope ``import torch`` put ~0.35s on the startup path of every CLI
invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from drevalpy.components.predictors._pair_loader import collect_predictions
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
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from .model_utils import Predictor as DIPKNetwork

_REFERENCE = LiteratureReference(
    repo_url="https://github.com/user15632/DIPK",
    citation_doi="10.1093/bib/bbae153",
    citation_text="DIPK deep integration model with BIONIC and MolGNet features.",
    deviations=(
        "Learning rate 1e-5 is the published TrainConfig value (DrEvalPy 1.7.0 used 1e-4). The predictor's "
        "learning rate (3e-6 to 1e-4, log), batch size (32, 64, 128) and dropout (0.1 to 0.5) are tuned: our "
        "addition, the published code has no search. "
        "Preserve the upstream autoencoder architecture, 20% masking and final-epoch encoder return. Add "
        "disjoint validation stopping to autoencoder/predictor; predictor restores best validation "
        "weights. Real MolGNet/PPI artifacts are required for raw-input integration."
    ),
)


@register(
    "dipk",
    description="DIPK BIONIC + MolGNet model.",
    reference=_REFERENCE,
    license="NOASSERTION",
    accelerator=Accelerator.OPTIONAL,
)
class DIPKPredictor(DevicePicklingMixin, Predictor):
    """DIPK predictor that trains an attention-based model on gene expression, BIONIC, and MolGNet features."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("gene_expression", "bionic_features")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("molgnet_features")
    requires_early_stopping: ClassVar[bool] = True

    #: Architecture and budget, never tuned: the epochs and patience are the published 100 and the stop on the
    #: early-stopping scope; ``heads`` is the documented deviation from the published single head.
    fixed_hyperparameters = {
        "heads": 2,
        "fc_layer_num": 3,
        "fc_layer_dim": [256, 128, 64, 32, 16, 1],
        "epochs": 100,
        "patience": 10,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed architecture and the three training knobs of the prediction network.

        The published code (``Task1/fold=0_model=0/TrainConfig.py``) has no search; the three entries are our
        addition. Learning rate 1e-5, batch size 64 and dropout 0.3 are the published values and the defaults.
        The range of the learning rate reaches 1e-4, the value DrEvalPy 1.7.0 used.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "lr": {"type": "float", "low": 3e-6, "high": 1e-4, "log": True, "default": 1e-5},
            "batch_size": {"type": "pow2", "low": 5, "high": 7, "default": 64},
            "dropout_rate": {"type": "float", "low": 0.1, "high": 0.5, "default": 0.3},
        }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the DIPK predictor.

        :param hyperparameters: Optional hyperparameter overrides.
        """
        super().__init__(hyperparameters)
        self._model: DIPKNetwork | None = None

    def _build_model(self) -> DIPKNetwork:
        """Construct the DIPK network from hyperparameters.

        :returns: Initialized DIPKNetwork placed on the target device.
        """
        from .model_utils import Predictor as DIPKNetwork

        hp = self._hyperparameters
        return DIPKNetwork(
            heads=hp["heads"],
            fc_layer_num=hp["fc_layer_num"],
            fc_layer_dim=hp["fc_layer_dim"],
            dropout_rate=hp["dropout_rate"],
        ).to(self._device)

    def _build_pairs(self, data: PredictorInput, *, response: bool = False) -> list[dict[str, torch.Tensor]]:
        """Construct one dictionary of feature tensors per pair of *data*.

        :param data: Pairs to build, with the feature blocks they index into.
        :param response: Whether to add each pair's response as its ``response`` target.
        :returns: List of pair dictionaries with tensor values.
        """
        import torch

        targets = data.response if response else None

        gene_block, sample_pair_idx = data.entity_matrix(Side.SAMPLE, "gene_expression")
        bionic_block, _ = data.entity_matrix(Side.SAMPLE, "bionic_features")
        drug_block, drug_pair_idx = data.entity_matrix(Side.DRUG, "molgnet_features")

        pairs: list[dict[str, torch.Tensor]] = []
        for i in range(len(sample_pair_idx)):
            sample_idx = sample_pair_idx[i]
            dr_idx = drug_pair_idx[i]

            pair: dict[str, torch.Tensor] = {
                "molgnet_features": torch.tensor(np.asarray(drug_block[dr_idx], dtype=np.float32)),
                "gene_expression": torch.tensor(np.asarray(gene_block[sample_idx], dtype=np.float32)),
                "bionic_features": torch.tensor(np.asarray(bionic_block[sample_idx], dtype=np.float32)),
            }
            if targets is not None:
                pair["response"] = torch.tensor([targets[i]], dtype=torch.float32)
            pairs.append(pair)
        return pairs

    def _build_loaders(self, data: PredictorInput) -> tuple[DataLoader, DataLoader]:
        """Build the training and early-stopping loaders.

        :param data: Featurized training batch; ``fit`` guarantees it early-stopping pairs.
        :returns: Tuple of ``(train_loader, es_loader)``.
        """
        train_pairs = self._build_pairs(data, response=True)
        es_pairs = self._build_pairs(cast("PredictorInput", data.stopping), response=True)

        return (
            self._loader(train_pairs, shuffle=True),
            self._loader(es_pairs, shuffle=True),
        )

    def _loader(self, pairs: list[dict[str, torch.Tensor]], *, shuffle: bool) -> DataLoader:
        """Wrap *pairs* in a padding-collated DataLoader.

        :param pairs: Per-pair dictionaries from :meth:`_build_pairs`.
        :param shuffle: Whether to shuffle each epoch.
        :returns: A DataLoader over the pairs.
        """
        from torch.utils.data import DataLoader

        return DataLoader(
            pairs,
            batch_size=self._hyperparameters["batch_size"],
            shuffle=shuffle,
            collate_fn=_collate,
        )

    def _fit(self, data: PredictorInput) -> None:
        """Train the DIPK model on a batch of pairs.

        :param data: Featurized batch with gene_expression, bionic_features, molgnet_features blocks.
        """
        import torch
        from torch import nn, optim

        train_loader, es_loader = self._build_loaders(data)

        model = self._build_model()
        self._model = model
        hp = self._hyperparameters

        loss_func = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=hp["lr"])

        def batch_loss(dl_batch: dict[str, torch.Tensor]) -> torch.Tensor:
            prediction = self._forward(model, dl_batch)
            return loss_func(torch.squeeze(prediction), torch.squeeze(dl_batch["response"].to(self._device)))

        train_with_early_stopping(
            model,
            EarlyStoppingRun(
                epochs=hp["epochs"],
                patience=hp["patience"],
                checkpoint_dir=data.training_context.checkpoint_dir,
                model_name="DIPK",
            ),
            Epoch(train_loader, batch_loss),
            Epoch(es_loader, batch_loss),
            optimizer,
            self._device,
        )

    def _forward(self, model: DIPKNetwork, dl_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Move one collated batch onto the device and run the network.

        :param model: The DIPK network.
        :param dl_batch: One collated batch from the loader.
        :returns: The network's raw output.
        """
        return model(
            molgnet_drug_features=dl_batch["molgnet_features"].to(self._device),
            gene_expression=dl_batch["gene_expression"].to(self._device),
            bionic=dl_batch["bionic_features"].to(self._device),
            molgnet_mask=dl_batch["molgnet_mask"].to(self._device),
        )

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Run DIPK inference on the given batch.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        pairs = self._build_pairs(data)
        test_loader = self._loader(pairs, shuffle=False)

        model = self._model
        return collect_predictions(model, test_loader, lambda dl_batch: self._forward(model, dl_batch))


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate pair dicts from :meth:`DIPKPredictor._build_pairs` into one zero-padded batch.

    :param batch: Per-pair dictionaries; they carry ``response`` only when built with ``response=True``.
    :returns: Batch with the padded atom features, their boolean mask, and ``response`` when the pairs hold targets.
    """
    import torch
    from torch.nn.utils.rnn import pad_sequence

    atoms = [pair["molgnet_features"] for pair in batch]
    result: dict[str, torch.Tensor] = {
        "molgnet_features": pad_sequence(atoms, batch_first=True),
        "molgnet_mask": pad_sequence([torch.ones(len(a), dtype=torch.bool) for a in atoms], batch_first=True),
        "gene_expression": torch.stack([pair["gene_expression"] for pair in batch]),
        "bionic_features": torch.stack([pair["bionic_features"] for pair in batch]),
    }
    if "response" in batch[0]:
        result["response"] = torch.stack([pair["response"] for pair in batch])
    return result
