"""Tissue-aware naive mean predictors."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.naive._category_means import effects_of, joint_codes, pair_codes, shrunk_effects
from drevalpy.components.predictors.naive._single_entity import SingleEntityNaivePredictor
from drevalpy.components.predictors.naive.effects import NaiveMeanEffectsPredictor
from drevalpy.registry.predictor import register
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput


@register(
    "naiveTissueMean",
    tags=("baseline",),
    description="Predict per-tissue mean response with global fallback.",
)
class NaiveTissueMeanPredictor(SingleEntityNaivePredictor):
    """Naive tissue mean predictor component."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("tissue")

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

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("tissue")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("oneHot")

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


@register(
    "naiveTissueDrugEffects",
    tags=("baseline",),
    description="Predict mean effects plus each drug's tissue offset, shrunk by its number of training pairs.",
)
class NaiveTissueDrugEffectsPredictor(NaiveMeanEffectsPredictor):
    """Naive mean effects plus a shrunk tissue-drug effect.

    ``NaiveMeanEffectsPredictor`` adds one effect per tissue, the same for every drug, so it cannot say that a
    drug works better in one tissue than its mean and the tissue's mean say. ``NaiveTissueDrugMeanPredictor``
    can, but rests each tissue-drug mean on however few training pairs it has, and falls back to the dataset
    mean for a combination without any. This predictor adds to the mean effects the mean residual of each
    tissue-drug combination with ``n`` training pairs, times ``n / (n + k)``: a combination with many pairs
    keeps nearly all of its offset, one with ``k`` pairs half of it, one without pairs none, so it falls back
    to the mean effects. ``k`` is the variance of the residuals within a combination over the variance of the
    true offsets between combinations, both estimated from the training residuals (the method of moments of
    an empirical Bayes random effect), so it takes no hyperparameter. When the combinations differ no more
    than their noise explains, it predicts as ``NaiveMeanEffectsPredictor`` does.
    """

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("oneHot", "tissue")

    _interaction_effects: np.ndarray = np.empty(0)

    def _interaction_codes(self, data: PredictorInput) -> tuple[np.ndarray, int]:
        """Return the tissue-drug combination code of each pair.

        :param data: Batch to read.
        :returns: One code per pair (``-1`` if its tissue or drug has no category) and the number of combinations.
        :raises ValueError: If the batch has no tissue block or it produced no columns.
        """
        _, (tissue, n_tissues) = self._cell_and_tissue(data)
        if n_tissues == 0:
            msg = "NaiveTissueDrugEffectsPredictor requires tissue featurizer output"
            raise ValueError(msg)
        drugs, n_drugs = pair_codes(data, Side.DRUG)
        return joint_codes(tissue, n_tissues, drugs, n_drugs)

    def _fit(self, data: PredictorInput) -> None:
        """Fit the mean effects, then the shrunk tissue-drug offsets on their residuals.

        :param data: Training batch.
        """
        codes, n_combinations = self._interaction_codes(data)
        super()._fit(data)
        residual = data.response - super()._predict(data)
        self._interaction_effects = shrunk_effects(codes, n_combinations, residual)

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Predict the mean effects plus the shrunk offset of each pair's tissue-drug combination.

        :param data: Pairs to score.
        :returns: One prediction per pair; the mean effects alone for a combination without training pairs.
        """
        codes, _ = self._interaction_codes(data)
        return super()._predict(data) + effects_of(codes, self._interaction_effects)
