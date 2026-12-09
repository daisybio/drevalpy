"""PaccMann block literature predictor.

Multimodal attention-based convolutional encoders (Manica et al., 2019): tokenized SMILES and gene
expression attend over each other. ``torch`` and ``.network`` are imported inside the methods that need
them: ``drevalpy.registry`` imports this module to register the ``paccMann`` predictor on
``import drevalpy``, so a module-scope ``import torch`` would put the training stack on the startup path
of every CLI invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from drevalpy.components.predictors._pair_loader import pair_loader, predict_pairs
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.literature._torch_training import (
    DevicePicklingMixin,
    EarlyStoppingRun,
    Epoch,
    FixedEpochRun,
    train_for_epochs,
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

    from drevalpy.types.data.feature_block import FeaturizerOutput

    from .network import PaccMannNetwork

TOKENS_BLOCK = "smiles_tokens"
VARIANTS_BLOCK = "smiles_token_variants"


def _build_network(
    hyperparameters: dict[str, Any], architecture: dict[str, int], device: torch.device
) -> PaccMannNetwork:
    """Construct the PaccMann network on *device*.

    :param hyperparameters: Hyperparameters holding the architecture keys.
    :param architecture: Sizes derived from the data: vocabulary size, padding length and gene count.
    :param device: Device the network is moved to.
    :returns: Initialized network.
    """
    from .network import PaccMannConfig, PaccMannNetwork

    return PaccMannNetwork(PaccMannConfig.from_hyperparameters({**hyperparameters, **architecture})).to(device)


_REFERENCE = LiteratureReference(
    repo_url="https://github.com/PaccMann/paccmann_predictor",
    citation_doi="10.1021/acs.molpharmaceut.9b00520",
    citation_text=(
        "Manica et al., Toward Explainable Anticancer Compound Sensitivity Prediction via Multimodal "
        "Attention-Based Convolutional Encoders, Molecular Pharmaceutics 2019."
    ),
    deviations=(
        "Learning rate (3e-4 to 1e-2, log), batch size (32 to 256), dropout (0.2 to 0.6) and weight decay "
        "(0, 1e-5, 1e-4, 1e-3) are tuned: our addition, the published configurations have no search and "
        "describe a larger network. "
        "Port of the DrEvalPy 1.7.0 reimplementation of the multimodal attention network, not the upstream "
        "code. Keeps the pytoda atom tokenizer and draws each row's SMILES from a fixed bank of 20 "
        "randomized variants per drug in every batch; stops on a disjoint validation set and scales "
        "expression on the training pairs."
    ),
)


@register(
    "paccMann",
    description="PaccMann: SMILES convolutions and gene expression linked by context attention.",
    reference=_REFERENCE,
    license="MIT",
    accelerator=Accelerator.OPTIONAL,
)
class PaccMannPredictor(DevicePicklingMixin, Predictor):
    """Registered PaccMann predictor consuming PredictorInput directly."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("gene_expression")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks(TOKENS_BLOCK, VARIANTS_BLOCK)
    supports_early_stopping: ClassVar[bool] = True

    fixed_hyperparameters = {
        "epochs": 10,
        "patience": 10,
        "smiles_embedding_size": 8,
        "filters": [16, 16, 16],
        "molecule_heads": [2, 2, 2, 2],
        "gene_heads": [2, 2, 2, 2],
        "batch_norm": True,
        "smiles_attention_size": 64,
        "gene_attention_size": 1,
        "molecule_temperature": 1.0,
        "gene_temperature": 1.0,
        "stacked_dense_hidden_sizes": [512, 256],
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed architecture and budget and the four training knobs.

        The published example configurations (``examples/IC50/*.json``) fix the learning rate at 1e-2 and the
        batch size at 256 or 2048 for a larger network (64 filters, 16-dimensional SMILES embedding, dense layers
        1024 and 512); they have no search. The four entries are our addition, around the DrEvalPy 1.7.0 values
        of this smaller network (learning rate 1e-3, batch size 64, dropout 0.5, no weight decay), with the
        learning rate and batch size ranges reaching the published 1e-2 and 256.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "learning_rate": {"type": "float", "low": 3e-4, "high": 1e-2, "log": True, "default": 1e-3},
            "batch_size": {"type": "pow2", "low": 5, "high": 8, "default": 64},
            "dropout": {"type": "float", "low": 0.2, "high": 0.6, "default": 0.5},
            "weight_decay": {"type": "categorical", "choices": [0.0, 1e-5, 1e-4, 1e-3], "default": 0.0},
        }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the PaccMann predictor.

        :param hyperparameters: Optional hyperparameter overrides.
        """
        super().__init__(hyperparameters)
        self._model: PaccMannNetwork | None = None

    @staticmethod
    def _architecture_from(data: PredictorInput) -> dict[str, int]:
        """Read the data-derived network sizes from the featurized batch.

        :param data: Batch holding the gene-expression and SMILES token blocks.
        :returns: Vocabulary size, padding length, gene count and variants per drug.
        :raises ValueError: If the SMILES token block carries no vocabulary size.
        """
        genes, _ = data.entity_matrix(Side.SAMPLE, "gene_expression")
        tokens, _ = data.entity_matrix(Side.DRUG, TOKENS_BLOCK)
        variants, _ = data.entity_matrix(Side.DRUG, VARIANTS_BLOCK)
        metadata = cast("FeaturizerOutput", data.drug).blocks[TOKENS_BLOCK].annotations or {}
        if "vocabulary_size" not in metadata:
            msg = "PaccMann needs the vocabulary size that the smilesTokens featurizer attaches to its token block"
            raise ValueError(msg)
        padding_length = tokens.shape[1]
        return {
            "smiles_vocabulary_size": int(metadata["vocabulary_size"]),
            "smiles_padding_length": padding_length,
            "number_of_genes": genes.shape[1],
            "n_variants": variants.shape[1] // padding_length,
        }

    def _batch_loss(self, model: PaccMannNetwork, n_variants: int | None) -> Any:
        """Build the per-batch MSE loss.

        :param model: Network to evaluate.
        :param n_variants: Variants per drug to draw from for each row, or ``None`` to read plain tokens.
        :returns: Function from a loader batch to its loss tensor.
        """
        import torch
        import torch.nn.functional as functional

        def batch_loss(loader_batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
            gene_inputs, drug_inputs, targets = (tensor.to(self._device) for tensor in loader_batch)
            if n_variants is None:
                smiles = drug_inputs.long()
            else:
                rows = drug_inputs.shape[0]
                variant = torch.randint(0, n_variants, (rows,)).to(self._device)
                smiles = drug_inputs.view(rows, n_variants, -1)[torch.arange(rows, device=self._device), variant].long()
            return functional.mse_loss(model(smiles, gene_inputs), targets.view(-1, 1))

        return batch_loss

    def _loaders(self, data: PredictorInput) -> tuple[DataLoader, DataLoader | None]:
        """Build the training and early-stopping loaders.

        :param data: Training batch, possibly with an early-stopping response.
        :returns: ``(train_loader, val_loader)``; the latter is ``None`` without early-stopping pairs.
        """
        gene_entity, _ = data.entity_matrix(Side.SAMPLE, "gene_expression")
        tokens, _ = data.entity_matrix(Side.DRUG, TOKENS_BLOCK)
        variants, _ = data.entity_matrix(Side.DRUG, VARIANTS_BLOCK)
        batch_size = self._hyperparameters["batch_size"]
        n_pairs = len(data)
        # The batch norm layers cannot process a batch of one sample. Drop a trailing batch of one, and
        # only then, so that training sets smaller than a batch stay usable.
        drop_last = n_pairs > batch_size and n_pairs % batch_size == 1
        train_loader = pair_loader(
            data, gene_entity, drug=variants, batch_size=batch_size, shuffle=True, drop_last=drop_last
        )
        stopping = data.stopping
        if stopping is None:
            return train_loader, None
        val_loader = pair_loader(stopping, gene_entity, drug=tokens, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    def _fit(self, data: PredictorInput) -> None:
        """Train the network, keeping the weights of the epoch with the lowest early-stopping loss.

        Each row is seen through one of the equivalent SMILES of its drug, drawn anew for every batch.
        Without early-stopping pairs the full epoch budget runs and the last weights are kept.

        :param data: Training batch with gene_expression, smiles_tokens and smiles_token_variants blocks.
        """
        import torch.optim as optim

        hp = self._hyperparameters
        architecture = self._architecture_from(data)
        model = _build_network(hp, architecture, self._device)
        self._model = model
        train_loader, val_loader = self._loaders(data)
        optimizer = optim.Adam(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
        train_loss = self._batch_loss(model, architecture["n_variants"])
        if val_loader is None:
            train_for_epochs(
                model,
                FixedEpochRun(epochs=hp["epochs"]),
                Epoch(train_loader, train_loss),
                optimizer,
            )
            return
        train_with_early_stopping(
            model,
            EarlyStoppingRun(
                epochs=hp["epochs"],
                patience=hp["patience"],
                checkpoint_dir=data.training_context.checkpoint_dir,
                model_name="PaccMann",
            ),
            Epoch(train_loader, train_loss),
            Epoch(val_loader, self._batch_loss(model, None)),
            optimizer,
            self._device,
        )

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Predict with each drug's own SMILES.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        model = cast("PaccMannNetwork", self._model)
        genes, _ = data.entity_matrix(Side.SAMPLE, "gene_expression")
        tokens, _ = data.entity_matrix(Side.DRUG, TOKENS_BLOCK)
        return predict_pairs(
            model,
            data,
            genes,
            tokens,
            batch_size=self._hyperparameters["batch_size"],
            device=self._device,
            forward=lambda gene_inputs, drug_inputs: model(drug_inputs.long(), gene_inputs),
        )
