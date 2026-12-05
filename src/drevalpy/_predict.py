"""Apply a fitted model to every sample-drug pair of a dataset: ``drevalpy.predict`` and ``drevalpy predict``."""

from __future__ import annotations

import numpy as np

from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.errors import InvalidInputError, NotFittedError
from drevalpy.evaluation import evaluate
from drevalpy.models.drp_model import DRPModel
from drevalpy.types import SelectionMask
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results.run import RunResult


def predict(model: DRPModel, dataset: DatasetLike) -> RunResult:
    """Predict every sample-drug pair of *dataset*, measured or not.

    The dataset need not be the one the model was trained on. Predictions are in the units of the response, since the
    model inverts its response transformation. A pair the model has no features for gets ``NaN``. The model's
    :attr:`~drevalpy.models.DRPModel.measure` selects the response that is compared against.

    The ground truth of a pair without a measured response is ``NaN``. ``metrics`` score only the pairs whose
    prediction and ground truth are both finite, as :func:`drevalpy.evaluation.evaluate` does for every run, so
    unmeasured pairs and pairs without features do not count. ``metrics`` is empty when no pair has both.

    :param model: Fitted model, such as one from :func:`drevalpy.final_model` or ``DRPModel.load``.
    :param dataset: Dataset, or the name or ``.h5mu`` path of one, or several to concatenate.
    :returns: The predictions of the full sample by drug grid with the observed responses and ids of the same pairs, in
        the layout of a run file. For the training dataset the metrics are in-sample.
    :raises NotFittedError: If the model is not fitted.
    :raises InvalidInputError: If *dataset* was set to another measure than the model's.
    """
    measure = model.measure
    if measure is None:
        raise NotFittedError(f"Model {model.name!r} must be trained or loaded before it predicts")
    data = resolve_dataset(dataset)
    if data.measure not in (measure, data.default_measure):
        msg = f"Model {model.name!r} was trained on {measure!r}, but the dataset is set to {data.measure!r}"
        raise InvalidInputError(msg)
    data = data.with_measure(measure)
    scope = SelectionMask(np.ones(data.response_matrix.shape, dtype=bool))
    pairs = ResponseTable.from_dataset(data, scope)
    predictions = model.predict(data, scope)
    return RunResult(
        identity=RunIdentity(
            model_name=model.name,
            dataset_name=data.name,
            split_mode="",
            fold_index=0,
            randomization=data.randomization,
            measure=measure,
        ),
        predictions=predictions,
        ground_truth=pairs.response,
        sample_ids=pairs.sample_ids,
        drug_ids=pairs.drug_ids,
        best_hyperparameters=model.hyperparameters,
        drug_hyperparameters=model.drug_hyperparameters,
        metrics=evaluate(predictions, pairs.response),
    )
