"""``FeatureBlock.annotations`` reach the predictor whole, however the entity rows of the block are subset."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pytest

import drevalpy
from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.abstract.single_drug import SingleDrugPredictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.registry.featurizer import register as register_featurizer
from drevalpy.registry.predictor import register as register_predictor
from drevalpy.types import SelectionMask
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput

pytestmark = pytest.mark.slow

#: What the featurizer attaches to its block, as GCNPath attaches the edges of the fold.
EDGES = {"relation": "RNA_Corr", "edge_index": [[0, 1], [1, 0]]}
BLOCK = "annotated"


class AnnotatedExpression(Featurizer):
    """Emit the expression of each sample as one block that carries *EDGES* as its annotations."""

    input_views: ClassVar[tuple[str, ...]] = ("gene_expression",)

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Declare the one block."""
        return {BLOCK: FeatureFormat.NUMERIC_MATRIX}

    def fit(self, source, entities):
        """Learn nothing."""
        return self

    def transform(self, source, ids):
        """Return the expression of *ids* with the annotations."""
        values = np.asarray(source.view("gene_expression", ids), dtype=np.float32)
        return FeaturizerOutput(ids, {BLOCK: FeatureBlock(values, annotations=EDGES)})


class SeenAnnotations(Predictor):
    """Keep the annotations of the sample block it is fitted and asked to predict with."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(BLOCK)
    drug_inputs: ClassVar[Inputs] = Inputs.none()
    seen: ClassVar[list[Any]] = []

    def _fit(self, data: PredictorInput) -> None:
        self.seen.append(data.sample.blocks[BLOCK].annotations)

    def _predict(self, data: PredictorInput) -> np.ndarray:
        self.seen.append(data.sample.blocks[BLOCK].annotations)
        return np.zeros(len(data))


class SeenAnnotationsPerDrug(SingleDrugPredictor):
    """The same, one drug at a time."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(BLOCK)
    seen: ClassVar[list[Any]] = []

    def _fit_drug(self, drug_id: str, data: PredictorInput) -> Any | None:
        self.seen.append(data.sample.blocks[BLOCK].annotations)
        return 0.0

    def _predict_drug(self, drug_id: str, model: Any, data: PredictorInput) -> np.ndarray:
        self.seen.append(data.sample.blocks[BLOCK].annotations)
        return np.zeros(len(data))


@pytest.fixture(autouse=True)
def _register() -> None:
    register_featurizer("annotatedExpression", side=Side.SAMPLE, description="annotated block", replace=True)(
        AnnotatedExpression
    )
    register_predictor("seenAnnotations", description="records annotations", replace=True)(SeenAnnotations)
    register_predictor("seenAnnotationsPerDrug", description="records annotations", replace=True)(
        SeenAnnotationsPerDrug
    )
    SeenAnnotations.seen.clear()
    SeenAnnotationsPerDrug.seen.clear()


@pytest.mark.parametrize(
    ("recipe", "recorder"),
    [
        ("annotatedExpression:seenAnnotations", SeenAnnotations),
        ("annotatedExpression:seenAnnotationsPerDrug", SeenAnnotationsPerDrug),
    ],
    ids=["multi-drug", "single-drug"],
)
def test_the_annotations_survive_the_row_subsets_of_a_fit_and_a_prediction(
    synthetic_dataset, recipe: str, recorder: type
) -> None:
    observed = ~np.isnan(synthetic_dataset.response_matrix)
    train, test = observed.copy(), observed.copy()
    train[20:] = False
    test[:20] = False
    model = DRPModel(ModelSpec.from_name(recipe))

    model.train(synthetic_dataset, SelectionMask(train))
    model.predict(synthetic_dataset, SelectionMask(test))

    assert len(recorder.seen) >= 2
    assert all(annotations == EDGES for annotations in recorder.seen)


def test_the_annotations_survive_the_rows_padded_for_an_unusable_sample() -> None:
    dataset = drevalpy.synthetic()
    observed = ~np.isnan(dataset.response_matrix)
    train = observed.copy()
    train[20:] = False
    model = DRPModel(ModelSpec.from_name("annotatedExpression:seenAnnotations"))
    expression = dataset.mdata.mod["gene_expression"]
    expression.X[0, :] = np.nan
    model.train(dataset, SelectionMask(train))

    model.predict(dataset, SelectionMask(observed))

    assert all(annotations == EDGES for annotations in SeenAnnotations.seen)
