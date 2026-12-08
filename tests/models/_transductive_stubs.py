"""Toy transductive and inductive components that record what their fit is given.

Each ``register_*`` function registers its class under a fixed name with ``replace=True``, so a test calls it
again without cleaning up (the autouse ``registry_snapshot`` fixture restores the registries afterwards).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.abstract.single_drug import SingleDrugPredictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.registry.featurizer import register as register_featurizer
from drevalpy.registry.predictor import register as register_predictor
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.predictor_input import PredictorInput, UnlabelledEntities


class _RecordingZScore(Featurizer):
    """Z-score ``gene_expression`` over the entities it is fitted on, and keep the unlabelled ones it was given."""

    input_views: ClassVar[tuple[str, ...]] = ("gene_expression",)

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Emit one block named after the class, so the two z-scores can be concatenated."""
        return {cls.__name__: FeatureFormat.NUMERIC_MATRIX}

    def __init__(self) -> None:
        """Start unfitted."""
        self.unlabelled: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Fit the mean and standard deviation over the training entities and any unlabelled ones."""
        self.unlabelled = entities.unlabelled
        ids = entities.train if entities.unlabelled is None else np.concatenate([entities.train, entities.unlabelled])
        matrix = np.asarray(source.view("gene_expression", ids), dtype=float)
        self._mean, self._std = matrix.mean(axis=0), matrix.std(axis=0) + 1e-6
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the z-scored expression of *ids*."""
        matrix = (np.asarray(source.view("gene_expression", ids), dtype=float) - self._mean) / self._std
        return dense_result(ids, type(self).__name__, matrix, None)


class TransductiveZScore(_RecordingZScore):
    """The z-score, registered as transductive: its fit covers the unlabelled samples."""


class InductiveZScore(_RecordingZScore):
    """The z-score, registered as inductive: its fit must never be given unlabelled samples."""


class _RecordingNeighbour(Predictor):
    """Predict a sample's mean training response; an unlabelled sample takes that of its nearest labelled sample.

    The fit keeps the ``data.unlabelled`` it got and the entity IDs of its sample table. A sample it has no value for
    raises ``KeyError`` at prediction, so a test sees a prediction that would need one.
    """

    sample_inputs: ClassVar[Inputs] = Inputs.matrix()
    drug_inputs: ClassVar[Inputs] = Inputs.none()

    def _fit(self, data: PredictorInput) -> None:
        self.unlabelled: UnlabelledEntities | None = data.unlabelled
        self.table_ids = data.sample.entity_ids
        matrix = data.sample.concatenated
        labelled_rows = np.unique(data.sample_pair_idx)
        sums = np.bincount(data.sample_pair_idx, weights=data.response, minlength=len(matrix))
        counts = np.bincount(data.sample_pair_idx, minlength=len(matrix))
        values = {str(data.sample.entity_ids[row]): sums[row] / counts[row] for row in labelled_rows}
        if data.unlabelled is not None:
            labelled = matrix[labelled_rows]
            for entity, row in zip(
                data.unlabelled.sample_ids, data.sample.rows_for(data.unlabelled.sample_ids), strict=True
            ):
                nearest = labelled_rows[np.argmin(np.linalg.norm(labelled - matrix[row], axis=1))]
                values[str(entity)] = values[str(data.sample.entity_ids[nearest])]
        self.values = values

    def _predict(self, data: PredictorInput) -> np.ndarray:
        return np.array([self.values[str(sample)] for sample in data.sample_ids], dtype=float)


class TransductiveNeighbour(_RecordingNeighbour):
    """The neighbour predictor, registered as transductive."""


class InductiveNeighbour(_RecordingNeighbour):
    """The neighbour predictor, registered as inductive: it can predict only its training samples."""


class TransductiveSingleDrug(SingleDrugPredictor):
    """Record the unlabelled samples each drug's model is given and predict the drug's mean training response."""

    sample_inputs: ClassVar[Inputs] = Inputs.matrix()

    def _fit_drug(self, drug_id: str, data: PredictorInput) -> Any | None:
        unlabelled = None if data.unlabelled is None else data.unlabelled.sample_ids
        return float(np.mean(data.response)), unlabelled, data.sample.entity_ids

    def _predict_drug(self, drug_id: str, model: Any, data: PredictorInput) -> np.ndarray:
        return np.full(len(data), model[0])


def register_transductive_stubs() -> None:
    """Register the stubs: ``transductiveZScore``, ``inductiveZScore``, ``transductiveNeighbour``, ...

    ... ``inductiveNeighbour`` and ``transductiveSingleDrug``.
    """
    register_featurizer(
        "transductiveZScore",
        side=Side.SAMPLE,
        description="z-score over the unlabelled too",
        transductive=True,
        replace=True,
    )(TransductiveZScore)
    register_featurizer("inductiveZScore", side=Side.SAMPLE, description="z-score over training", replace=True)(
        InductiveZScore
    )
    register_predictor("transductiveNeighbour", description="nearest labelled sample", transductive=True, replace=True)(
        TransductiveNeighbour
    )
    register_predictor("inductiveNeighbour", description="training samples only", replace=True)(InductiveNeighbour)
    register_predictor("transductiveSingleDrug", description="records per drug", transductive=True, replace=True)(
        TransductiveSingleDrug
    )
