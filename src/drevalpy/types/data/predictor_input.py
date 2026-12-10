"""Canonical predictor input container for component-based models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.data.training_context import TrainingContext


@dataclass(frozen=True)
class UnlabelledEntities:
    """The entities a transductive predictor sees when fitted but has no training pair of.

    Each ID has a row in the entity table of its side (``PredictorInput.sample`` and ``.drug``), so a
    predictor reads their features through ``rows_for``. They are entities, never pairs: which of their
    pairs exist, and their responses, are not given.
    """

    #: Unlabelled sample IDs, unique.
    sample_ids: np.ndarray
    #: Unlabelled drug IDs, unique.
    drug_ids: np.ndarray


@dataclass(frozen=True)
class PredictorInput:
    """Response pairs indexed into canonical per-side featurizer results.

    ``sample_pair_idx`` and ``drug_pair_idx`` are derived from ``sample`` and ``drug`` on
    construction. ``stopping`` holds the early-stopping pairs as a ``PredictorInput`` of their own, over
    the same entity tables (``None`` without them), so a predictor reads their pair indices the same way
    as the training ones. ``pairs.layers`` holds the training-time response layers a predictor declares
    in ``Predictor.response_layers``, one value per pair; it is empty at prediction, where
    ``pairs.response`` is ``NaN``.

    ``unlabelled`` holds the entities a transductive predictor may read when it is fitted: those the model
    will be asked to predict that have no training pair. ``Predictor.fit`` sets it to ``None`` for a
    predictor not registered as transductive, and it is ``None`` at prediction.
    """

    pairs: ResponseTable
    sample: FeaturizerOutput
    drug: FeaturizerOutput | None = None
    stopping: PredictorInput | None = field(default=None, repr=False, compare=False)
    training_context: TrainingContext = field(default_factory=TrainingContext)
    unlabelled: UnlabelledEntities | None = field(default=None, repr=False, compare=False)

    @cached_property
    def sample_pair_idx(self) -> np.ndarray:
        """Row of each pair's sample in ``sample``."""
        return self.sample.rows_for(self.pairs.sample_ids)

    @cached_property
    def drug_pair_idx(self) -> np.ndarray | None:
        """Row of each pair's drug in ``drug``; ``None`` without drug features."""
        return None if self.drug is None else self.drug.rows_for(self.pairs.drug_ids)

    def __post_init__(self) -> None:
        """Resolve both indices now, so an unknown identifier fails at construction."""
        _ = self.sample_pair_idx, self.drug_pair_idx

    @property
    def sample_ids(self) -> np.ndarray:
        """Sample identifier of each pair."""
        return self.pairs.sample_ids

    @property
    def drug_ids(self) -> np.ndarray:
        """Drug identifier of each pair."""
        return self.pairs.drug_ids

    @property
    def response(self) -> np.ndarray:
        """Response of each pair; ``NaN`` where unknown."""
        return self.pairs.response

    @property
    def response_layers(self) -> Mapping[str, np.ndarray]:
        """Training-time response layers by name, one value per pair."""
        return self.pairs.layers

    def __len__(self) -> int:
        """Return the number of requested sample/drug response pairs.

        :returns: Number of pairs.
        """
        return len(self.pairs)

    def entity_matrix(self, side: Side, block: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return one side's features per entity, and the entity row of each pair.

        Raises ``ValueError`` (from :attr:`FeaturizerOutput.concatenated`) if a numeric feature
        block is not a two-dimensional numeric array.

        :param side: Which side's features to read.
        :param block: Name of one feature block to read; ``None`` reads all numeric blocks, concatenated by
            :attr:`FeaturizerOutput.concatenated`. A one-dimensional block is read as a single column.
        :returns: The matrix with one row per entity, and for each pair the row of its entity in it.
        :raises ValueError: If the drug side is asked for but the input has no drug features, or *block*
            is not one of the side's blocks.
        """
        table, indices = (self.sample, self.sample_pair_idx) if side == Side.SAMPLE else (self.drug, self.drug_pair_idx)
        if table is None or indices is None:
            raise ValueError(f"The input has no {side} features")
        if block is None:
            return table.concatenated, indices
        if block not in table.blocks:
            raise ValueError(f"The {side} features have no block {block!r}")
        return table.blocks[block].values, indices

    def pair_matrix(self, side: Side, block: str | None = None) -> np.ndarray:
        """Return one side's features for each pair: its entity-level rows in the order of the pairs.

        Raises ``ValueError`` as :meth:`entity_matrix` does.

        :param side: Which side's features to read.
        :param block: Name of one feature block to read; ``None`` reads all numeric blocks, concatenated.
        :returns: Matrix with one row per pair.
        """
        matrix, indices = self.entity_matrix(side, block)
        return matrix[indices]

    def to_feature_matrix(self) -> np.ndarray:
        """Return the dense design matrix in the input's requested pair order.

        :returns: Sample and drug feature matrices side by side, one row per pair; they add no columns for
            a side without features.
        """
        sides = (Side.SAMPLE,) if self.drug is None else (Side.SAMPLE, Side.DRUG)
        arrays = [matrix for matrix in (self.pair_matrix(side) for side in sides) if matrix.shape[1]]
        if not arrays:
            return np.empty((len(self), 0), dtype=np.float32)
        return np.concatenate(arrays, axis=1)

    def __getitem__(self, selector: np.ndarray | slice) -> PredictorInput:
        """Select pairs by boolean/integer mask or slice, sharing entity payloads and the early-stopping pairs.

        The early-stopping pairs and the unlabelled entities are not part of the selection: they pass
        through unchanged, since they need not share a drug or a sample with the training pairs.

        :param selector: Boolean mask, integer index array, or slice over the pairs.
        :returns: Independent pair selection over the same canonical features.
        :raises ValueError: If a boolean mask does not match ``len(self)``.
        """
        if not isinstance(selector, slice):
            selector = np.asarray(selector)
            if selector.dtype == bool and selector.shape != (len(self),):
                raise ValueError("subset mask must be a one-dimensional boolean array matching len(self)")
        return replace(self, pairs=self.pairs[selector])
