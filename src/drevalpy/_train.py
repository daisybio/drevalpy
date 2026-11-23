"""Final model: train one model on every pair of a dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data import CurveQuality, load
from drevalpy.data.splitters import observed_mask
from drevalpy.errors import InvalidInputError
from drevalpy.execution._fit import fit
from drevalpy.models.drp_model import DRPModel
from drevalpy.models.spec import ModelSpec
from drevalpy.models.tuning import Tuning
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.data.dataset import Dataset

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer

#: Fraction of the pairs held out for tuning and early stopping, as the ``validation_ratio`` of a split.
VALIDATION_RATIO = 0.1


def _holdout_fold(dataset: Dataset, quality: CurveQuality | None, seed: int) -> Fold:
    """Split all usable pairs into a training set and the validation slice a run would set aside.

    :param dataset: Dataset whose usable pairs are the final training set.
    :param quality: Curve-quality rule a pair must pass, or ``None`` for the default rule.
    :param seed: Root seed of the holdout draw.
    :returns: One fold with an empty test set.
    :raises InvalidInputError: If fewer than two pairs are usable.
    """
    observed = observed_mask(dataset, CurveQuality.default() if quality is None else quality)
    pairs = np.argwhere(observed)
    if len(pairs) < 2:
        raise InvalidInputError(f"Dataset '{dataset.name}' has {len(pairs)} usable pair(s); training needs at least 2.")
    n_val = max(1, int(len(pairs) * VALIDATION_RATIO))
    order = np.random.default_rng(seed).permutation(len(pairs))
    val = SelectionMask.from_pairs(pairs[order[:n_val]], observed.shape)
    train = SelectionMask.from_pairs(pairs[order[n_val:]], observed.shape)
    nothing = SelectionMask(np.zeros(observed.shape, dtype=bool))
    return Fold(train, nothing, val, {"split_mode": "LPO", "fold_index": 0})


def train(
    model: ModelSpec | str,
    dataset: Dataset | str,
    *,
    tuning: Tuning | None = Tuning(),
    response_transformation: ResponseTransformer | None = None,
    quality: CurveQuality | None = None,
    measure: str | None = None,
    seed: int = 42,
    n_jobs: int = 1,
) -> DRPModel:
    """Train a model on every usable pair of a dataset, for later use on new data.

    Unlike :func:`drevalpy.experiment` there is no test set. A random 10% of the pairs is set aside as a
    validation slice, as in a run. Tuning, when enabled, scores on it. A model that stops early
    keeps a quarter of it as its early-stopping set, and every other pair is a training pair. A
    single-drug model fits one estimator per drug through its own routing. Save the result with
    :meth:`~drevalpy.models.DRPModel.save` and apply it with :meth:`~drevalpy.models.DRPModel.load`
    and :meth:`~drevalpy.models.DRPModel.predict`. The fitted response transformation is part of
    the checkpoint.

    :param model: Model recipe, or the zoo name or recipe string of one.
    :param dataset: Dataset, or the name or ``.h5mu`` path of one.
    :param tuning: Hyperparameter tuning settings; ``None`` fits the model's default hyperparameters without tuning.
    :param response_transformation: Optional unfitted response transformation, cloned for every fit. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param quality: Curve-quality rule a pair must pass to be used; ``None`` means
        ``CurveQuality.default()``, as for :func:`drevalpy.experiment`.
    :param measure: Response measure to train on, as for :func:`drevalpy.experiment`; the model remembers it
        (:attr:`~drevalpy.models.DRPModel.measure`) and predicts it.
    :param seed: Root seed of the validation slice, the tuning and the final fit.
    :param n_jobs: Number of worker processes a single-drug model fits its per-drug models in, during tuning and in the
        final fit; ``-1`` uses all CPUs. The model does not depend on it, and other models ignore it.
    :returns: The fitted model.
    """
    check_n_jobs(n_jobs)
    spec = ModelSpec.from_name(model) if isinstance(model, str) else model
    data = load(dataset) if isinstance(dataset, str) else dataset
    if measure is not None:
        data = data.with_measure(measure)
    model, _ = fit(
        spec,
        data,
        _holdout_fold(data, quality, seed),
        tuning=tuning,
        seed=seed,
        response_transformation=response_transformation,
        n_jobs=n_jobs,
    )
    return model
