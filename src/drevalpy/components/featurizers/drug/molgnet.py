"""MolGNet drug featurizer for DIPK with on-the-fly computation fallback."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np

from drevalpy._utils.torch_io import load_state_dict
from drevalpy.components.featurizers._dense import stored_or_computed
from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.data.artifacts import get_artifact
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import BlockSpec, FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

_BLOCK = "molgnet_features"


@register(
    "molgnet",
    side=Side.DRUG,
    description="MolGNet drug embeddings loaded from pre-computed view or computed on the fly.",
    artifact_license="NOASSERTION",
)
class MolGNetDrugFeaturizer(Featurizer):
    """Expose variable-size MolGNet tensors with on-the-fly fallback."""

    input_views: ClassVar[tuple[str, ...]] = ("molgnet_features",)
    source_views: ClassVar[tuple[str, ...]] = ("canonical_smiles",)

    def __init__(self, *, view: str = "molgnet_features") -> None:
        """Store the MolGNet view name.

        :param view: Feature view name containing MolGNet tensors.
        """
        self._view = view

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> tuple[BlockSpec, ...]:
        """Return the single ragged ``molgnet_features`` block.

        :param config: Featurizer config; unused.
        :returns: One ragged block spec.
        """
        return (BlockSpec(_BLOCK, FeatureFormat.RAGGED_SEQUENCE),)

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return one MolGNet node matrix per drug.

        :param source: Drug feature source.
        :param ids: Drug IDs, in output order.
        :returns: Result with the ragged ``molgnet_features`` block.
        """
        rows = molgnet_node_matrices(source, self._view, ids)
        return FeaturizerOutput(
            ids,
            {_BLOCK: FeatureBlock(np.array(rows, dtype=object), FeatureFormat.RAGGED_SEQUENCE)},
        )


def molgnet_node_matrices(source: FeatureSource, view: str, ids: np.ndarray) -> list[np.ndarray]:
    """Return the MolGNet node matrix of every drug: from *view* when stored, else computed from its SMILES.

    :param source: Drug feature source.
    :param view: View holding the node matrices.
    :param ids: Drug IDs, in output order.
    :returns: One ``(n_atoms, n_dim)`` matrix per ID.
    :raises KeyError: If a drug has no stored matrix and none can be computed from its SMILES.
    """
    stored = source.view(view, ids) if view in source else [None] * len(ids)
    rows = [None if row is None else np.asarray(row) for row in stored]
    return stored_or_computed(rows, ids, source, _compute_molgnet_embedding, view)


@lru_cache(maxsize=1)
def _load_molgnet() -> Any:
    """Build the MolGNet network with the pre-trained weights, once, in eval mode.

    :returns: The ``MolGNet`` module.
    """
    from drevalpy.components.featurizers.drug._molgnet_network import MolGNet

    checkpoint = load_state_dict(get_artifact("MolGNet.pt"), map_location="cpu")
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
