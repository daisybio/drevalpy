"""Tune and train the final model of one fold, then predict its test scope.

:func:`fit` prepares the fold and fits the model for ``drevalpy.experiment``, ``drevalpy.run``,
``drevalpy.final_model`` and the golden recorder. The normalization reference ``NaiveMeanEffectsPredictor``
is always fitted on the untransformed response. For runs with tuning disabled, the tuner returns the
model spec's values. A transductive model is fitted with the test scope as its unlabelled scope, as each tuning
trial is with its validation scope; an inductive model ignores it.

After the final prediction, :func:`fit` checks the non-finite (NaN or infinite) predictions on the test scope, with the
rule written in the "Missing and degenerate input" section of the metrics reference: at most
:data:`MAX_NAN_PREDICTION_SHARE` of them, or ``DREVALPY_MAX_NAN_PREDICTION_SHARE`` when it is set. The
run's ``execution`` record keeps the share that applied. Tuning trials are not checked.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from drevalpy._utils.seed import fit_seed, seed_everything
from drevalpy.errors import NaNPredictionError
from drevalpy.evaluation import evaluate
from drevalpy.execution._execution import execution_record, prepare_fold
from drevalpy.execution._study import study_coverage
from drevalpy.execution._tracking import Tracking, log_summary
from drevalpy.models.drp_model import DRPModel
from drevalpy.models.spec import ModelSpec
from drevalpy.models.tuning.tune import tune_spec
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results.experiment import NORMALIZATION_REFERENCE
from drevalpy.types.results.run import RunResult

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer
    from drevalpy.models.tuning import Tuning
    from drevalpy.types.data.dataset import Dataset
    from drevalpy.types.data.fold import Fold

logger = logging.getLogger(__name__)

#: Largest share of non-finite (NaN or infinite) test predictions, among pairs with a finite response, that a run may
#: have and still be scored; a larger share raises :class:`~drevalpy.errors.NaNPredictionError`.
#: ``DREVALPY_MAX_NAN_PREDICTION_SHARE`` replaces it.
MAX_NAN_PREDICTION_SHARE = 0.2


def max_nan_prediction_share() -> float:
    """Return the largest share of non-finite test predictions a run may have, logging one that is not the default.

    :returns: ``DREVALPY_MAX_NAN_PREDICTION_SHARE`` when it is set, else :data:`MAX_NAN_PREDICTION_SHARE`.
    """
    from drevalpy._utils.settings import Settings

    share = Settings().max_nan_prediction_share
    if share is None or share == MAX_NAN_PREDICTION_SHARE:
        return MAX_NAN_PREDICTION_SHARE
    logger.info(
        "DREVALPY_MAX_NAN_PREDICTION_SHARE: a run may have up to %s of NaN or infinite test predictions (default %s)",
        f"{share:.0%}",
        f"{MAX_NAN_PREDICTION_SHARE:.0%}",
    )
    return share


def fit(
    spec: ModelSpec,
    dataset: Dataset,
    fold: Fold,
    *,
    tuning: Tuning | None,
    seed: int,
    response_transformation: ResponseTransformer | None = None,
    wandb_project: str | None = None,
    n_jobs: int = 1,
) -> tuple[DRPModel, RunResult]:
    """Prepare the fold, tune and train the model, and score the test scope.

    Tuning and the final fit are each seeded from the root seed and the run identity. With
    *wandb_project*, every trial gets a W&B run and the final fit one more, which records the
    test metrics.

    :param spec: Named, unfitted model spec.
    :param dataset: Full dataset with all features. It trains and scores on the response measure the fold was split
        on, as :attr:`~drevalpy.types.data.fold.Fold.measure` records, when the fold has one.
    :param fold: Original fold before any early-stopping holdout.
    :param tuning: The hyperparameter search; ``None`` fits the recipe's own values.
    :param seed: Root seed from which the fit seed is derived.
    :param response_transformation: Optional unfitted response transformation, cloned for every fit. The
        normalization reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param wandb_project: W&B project to log to; ``None`` disables tracking.
    :param n_jobs: CPUs of the fit: worker processes of a single-drug predictor, threads of any other.
    :returns: The fitted model and the run result: the chosen hyperparameters, the trials and the test-scope
        predictions and metrics, which are empty when the fold has no test scope (``drevalpy.final_model``).
    """
    if fold.measure is not None:
        dataset = dataset.with_measure(fold.measure)
    fold = prepare_fold(spec, dataset, fold)
    if response_transformation is not None and spec.name == NORMALIZATION_REFERENCE:
        logger.info("%s trains on the untransformed response: it is the normalization reference", spec.name)
        response_transformation = None
    execution = execution_record(spec, fold, tuning=None if tuning is None else tuning.to_metadata(seed), seed=seed)
    max_nan_share = max_nan_prediction_share()
    execution["max_nan_prediction_share"] = max_nan_share
    identity = RunIdentity.from_fold(spec.name, dataset, fold)
    tracking = Tracking(
        project=wandb_project,
        name=f"{identity.model_name}_split{identity.fold_index}",
        tags=(identity.model_name, identity.split_mode, dataset.name),
        config={
            "model_name": identity.model_name,
            "dataset": dataset.name,
            "split_mode": identity.split_mode,
            "fold_index": identity.fold_index,
            "hyperparameter_tuning": tuning is not None,
        },
    )
    rng_seed = fit_seed(seed, identity)
    seed_everything(rng_seed)
    best_spec, trials = tune_spec(
        spec,
        dataset,
        fold,
        tuning=tuning,
        seed=seed,
        tracking=tracking,
        response_transformation=response_transformation,
        n_jobs=n_jobs,
    )
    model = DRPModel(best_spec, response_transformation=response_transformation)
    positions: list[np.ndarray] | None = [] if fold.study_digest is not None else None
    if positions is not None:
        model._fit_positions = positions
    best = model.hyperparameters
    drug_best = model.drug_hyperparameters
    logger.info("Best hyperparameters: %s", best)
    if drug_best:
        logger.info("Drug hyperparameters of %d drugs: %s", len(drug_best), drug_best)
    with tracking.final(best):
        seed_everything(rng_seed)
        training = fold.train_val
        logger.info("Training %s on %d pairs", spec.name, len(training))
        model.train(dataset, training, early_stopping_scope=fold.stopping, unlabelled_scope=fold.test, n_jobs=n_jobs)
        if positions is not None:
            execution["study_coverage"] = study_coverage(dataset, fold, positions)
            model._fit_positions = None
        test = ResponseTable.from_dataset(dataset, fold.test)
        if len(test.response) == 0:  # ``drevalpy.final_model`` has no test set
            predictions, metrics = np.empty(0), {}
        else:
            predictions = model.predict(dataset, fold.test, n_jobs=n_jobs)
            _check_non_finite_predictions(identity.model_name, predictions, test.response, max_nan_share)
            metrics = evaluate(predictions, test.response)
            log_summary({f"test_{key}": value for key, value in metrics.items()})
    result = RunResult(
        identity=identity,
        predictions=predictions,
        ground_truth=test.response,
        sample_ids=test.sample_ids,
        drug_ids=test.drug_ids,
        best_hyperparameters=best,
        drug_hyperparameters=drug_best,
        metrics=metrics,
        execution=execution,
        trials=trials or None,
    )
    return model, result


def _check_non_finite_predictions(
    model_name: str,
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    max_share: float = MAX_NAN_PREDICTION_SHARE,
) -> None:
    """Warn about non-finite test predictions and refuse to score a run with too many of them.

    Only pairs with a finite response count, since scoring drops the others anyway.

    :param model_name: Model name, for the messages.
    :param predictions: One prediction per test pair.
    :param ground_truth: The observed response of each test pair.
    :param max_share: Largest share of the pairs with a finite response that may have a NaN or infinite prediction.
    :raises NaNPredictionError: If more than *max_share* of the pairs with a finite response have a NaN or
        infinite prediction.
    """
    scored = np.isfinite(ground_truth)
    n_pairs = int(scored.sum())
    n_bad = int((~np.isfinite(predictions[scored])).sum())
    if n_bad == 0:
        return
    logger.warning(
        "%s: %d of %d test predictions are NaN or infinite and are excluded from scoring", model_name, n_bad, n_pairs
    )
    if n_bad > max_share * n_pairs:
        raise NaNPredictionError(
            f"{model_name}: {n_bad} of {n_pairs} test predictions are NaN or infinite, more than "
            f"{max_share:.0%}; the model cannot predict these pairs, for example because "
            "their features are missing or it has no state for their sample or drug. "
            "DREVALPY_MAX_NAN_PREDICTION_SHARE sets the share."
        )
