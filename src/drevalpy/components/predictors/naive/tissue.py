"""Tissue-aware naive mean predictors."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.naive._category_means import joint_codes, pair_codes
from drevalpy.components.predictors.naive._single_entity import SingleEntityNaivePredictor
from drevalpy.registry.predictor import register
from drevalpy.types.data.feature_format import BlockSpec
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput


@register(
    "naiveTissueMean",
    tags=("baseline",),
    description="Predict per-tissue mean response with global fallback.",
)
class NaiveTissueMeanPredictor(SingleEntityNaivePredictor):
    """Naive tissue mean predictor component."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(BlockSpec("tissue"))

    def _codes(self, data: PredictorInput) -> tuple[np.ndarray, int]:
        """Return the tissue code of each pair.

        :param data: Batch to read.
        :returns: One code per pair (``-1`` for a sample without a tissue) and the number of tissues.
        :raises ValueError: If the tissue featurizer produced no columns.
        """
        codes, n_tissues = super()._codes(data)
        if n_tissues == 0:
            msg = "NaiveTissueMeanPredictor requires tissue featurizer output"
            raise ValueError(msg)
        return codes, n_tissues


@register(
    "naiveTissueDrugMean",
    tags=("baseline",),
    description="Predict per tissue-drug combination mean response.",
)
class NaiveTissueDrugMeanPredictor(SingleEntityNaivePredictor):
    """Naive tissue drug mean predictor component."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(BlockSpec("tissue"))
    drug_inputs: ClassVar[Inputs] = Inputs.blocks(BlockSpec("oneHot"))

    def _codes(self, data: PredictorInput) -> tuple[np.ndarray, int]:
        """Return the tissue-drug combination code of each pair.

        :param data: Batch to read.
        :returns: One code per pair (``-1`` if its tissue or drug has no category) and the number of combinations.
        :raises ValueError: If the tissue or drug featurizer produced no columns.
        """
        tissue, n_tissues = pair_codes(data, Side.SAMPLE)
        drugs, n_drugs = pair_codes(data, Side.DRUG)
        if n_tissues == 0 or n_drugs == 0:
            msg = "NaiveTissueDrugMeanPredictor requires tissue featurizer output"
            raise ValueError(msg)
        return joint_codes(tissue, n_tissues, drugs, n_drugs)
