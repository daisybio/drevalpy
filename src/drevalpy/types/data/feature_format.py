"""The payload format of a feature block.

A featurizer declares the blocks it emits in
:meth:`~drevalpy.components.featurizers.featurizer.Featurizer.output_blocks` as a mapping from
block name to :class:`FeatureFormat`, and stores the same format on every
:class:`~drevalpy.types.data.feature_block.FeatureBlock` it returns. A predictor names the blocks
it reads in ``sample_inputs`` / ``drug_inputs`` (:mod:`drevalpy.components.predictors.inputs`);
the name is the contract, so the format is stated once, by the featurizer. Config validation
checks the names, and that a matrix predictor gets only numeric blocks.
"""

from __future__ import annotations

from enum import StrEnum


class FeatureFormat(StrEnum):
    """Runtime payload format of a feature block.

    * ``NUMERIC_MATRIX``: 2D numeric array with one row per entity.
    * ``GRAPH``: 1D object array of per-entity graph payloads.
    * ``RAGGED_SEQUENCE``: 1D object array of variable-length per-entity arrays (such as
      MolGNet's ``(n_atoms, 768)`` node embeddings where ``n_atoms`` varies per drug).
    """

    NUMERIC_MATRIX = "numeric_matrix"
    GRAPH = "graph"
    RAGGED_SEQUENCE = "ragged_sequence"
