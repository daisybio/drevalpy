"""MolGNet drug featurizer for DIPK: node embeddings computed from the SMILES.

A dataset cannot store the embeddings as a view: a ``(n_atoms, 768)`` matrix per drug, with ``n_atoms``
varying, has no ``(n_drugs, n_features)`` form and
:meth:`drevalpy.types.data.feature_source.FeatureSource.view` rejects such a view. So the featurizer
reads only the SMILES.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np

from drevalpy._utils.torch_io import load_state_dict
from drevalpy.components.featurizers._dense import smiles_mask, stored_or_computed
from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.data.artifacts import get_artifact
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

_BLOCK = "molgnet_features"


@register(
    "molgnet",
    side=Side.DRUG,
    description="MolGNet drug node embeddings computed from the SMILES.",
    artifact_license="NOASSERTION",
)
class MolGNetDrugFeaturizer(Featurizer):
    """Compute the variable-size MolGNet node matrix of each drug from its SMILES."""

    source_views: ClassVar[tuple[str, ...]] = ("canonical_smiles",)

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Return the single ragged ``molgnet_features`` block.

        :param config: Featurizer config; unused.
        :returns: The one block, a ragged sequence block.
        """
        return {_BLOCK: FeatureFormat.RAGGED_SEQUENCE}

    def valid_mask(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Flag the drugs that have a SMILES to compute the node matrix from.

        :param source: Drug feature source.
        :param ids: Drug IDs to check.
        :returns: Boolean mask; a drug without a SMILES is left out of the fit and predicted as NaN.
        """
        return smiles_mask(source, ids)

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return one MolGNet node matrix per drug.

        :param source: Drug feature source.
        :param ids: Drug IDs, in output order.
        :returns: Result with the ragged ``molgnet_features`` block.
        """
        rows = np.empty(len(ids), dtype=object)
        for index, matrix in enumerate(molgnet_node_matrices(source, ids)):
            rows[index] = matrix
        return FeaturizerOutput(ids, {_BLOCK: FeatureBlock(rows, FeatureFormat.RAGGED_SEQUENCE)})


def molgnet_node_matrices(source: FeatureSource, ids: np.ndarray) -> list[np.ndarray]:
    """Return the MolGNet node matrix of every drug, computed from its SMILES.

    A drug whose SMILES is missing or cannot be parsed raises ``KeyError``.

    :param source: Drug feature source.
    :param ids: Drug IDs, in output order.
    :returns: One ``(n_atoms, n_dim)`` matrix per ID.
    """
    return stored_or_computed([None] * len(ids), ids, source, _compute_molgnet_embedding, _BLOCK)


@lru_cache(maxsize=1)
def _load_molgnet() -> Any:
    """Build the MolGNet network with the pre-trained weights, once, in eval mode.

    The random initial weights the pre-trained ones replace are drawn under
    :func:`torch.random.fork_rng`, so loading the network leaves the global random state as it
    was: a model trained after featurizing draws the same numbers whether or not the network was
    already loaded in the process.

    :returns: The ``MolGNet`` module.
    """
    import torch

    from drevalpy.components.featurizers.drug._molgnet_network import MolGNet

    checkpoint = load_state_dict(get_artifact("MolGNet.pt"), map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model = MolGNet(num_layer=5, emb_dim=768, heads=12, num_message_passing=3, drop_ratio=0.0)
    model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint)
    model.eval()
    return model


def _compute_molgnet_embedding(smiles: str) -> np.ndarray | None:
    """Compute MolGNet node embedding for a SMILES using the pre-trained checkpoint.

    :param smiles: SMILES string.
    :returns: Numpy array of shape (n_atoms, 768) or None.
    :raises ImportError: If torch or rdkit is not installed.
    """
    try:
        import torch
    except ImportError as err:
        msg = "torch and torch_geometric are required for on-the-fly MolGNet computation"
        raise ImportError(msg) from err
    try:
        from rdkit import Chem
    except ImportError as err:
        msg = "rdkit is required for on-the-fly MolGNet computation: pip install rdkit"
        raise ImportError(msg) from err

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    from drevalpy.components.featurizers.drug._molgnet_network import mol_to_graph_data_obj_complex

    model = _load_molgnet()
    with torch.no_grad():
        return model(mol_to_graph_data_obj_complex(mol)).cpu().numpy()
