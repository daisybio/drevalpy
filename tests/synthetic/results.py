"""Result-object factories standing in for a completed training run.

Defaults satisfy every plot requirement: three models (Friedman needs three), equal fold counts,
enough pairs per fold, and ``NaiveMeanEffectsPredictor`` as the default normalization reference.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from drevalpy.evaluation import Metric
from drevalpy.types.data.dataset._dataset import DEFAULT_MEASURE
from drevalpy.types.enums import RandomizationMode, RandomizationType
from drevalpy.types.randomization import Randomization
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results.experiment import ExperimentResult
from drevalpy.types.results.failure import RunFailure
from drevalpy.types.results.model import ModelResult
from drevalpy.types.results.run import RunResult, TrialResult

#: ``normalize()`` uses this name as its default reference model.
REFERENCE_MODEL: Final = "NaiveMeanEffectsPredictor"

#: Three models keeps ``critical_difference`` (Friedman test) constructible.
DEFAULT_MODEL_NAMES: Final = (REFERENCE_MODEL, "ElasticNet", "RandomForest")

DEFAULT_DATASET_NAME: Final = "SyntheticDataset"
DEFAULT_SPLIT_MODE: Final = "LPO"

#: The shape ``make_experiment_result()`` builds: models, folds per model, pairs per fold, and the distinct
#: samples and drugs the pair ids cycle through.
DEFAULT_N_MODELS: Final = len(DEFAULT_MODEL_NAMES)
DEFAULT_N_FOLDS: Final = 3
DEFAULT_N_PAIRS: Final = 20
DEFAULT_N_SAMPLES: Final = 5
DEFAULT_N_DRUGS: Final = 4


def make_randomization(mode: str = "SVRC", view: str = "gene_expression") -> Randomization:
    """Build the randomization test of *mode* and *view*, with fixed seeds."""
    return Randomization(
        mode=RandomizationMode(mode),
        view=view,
        type=RandomizationType.PERMUTATION,
        views=(view,),
        root_seed=42,
        effective_seed=7,
    )


def make_metrics(*, seed: int = 0) -> dict[str, float]:
    """A metrics dict holding every metric name, deterministic per *seed*."""
    rng = np.random.default_rng(seed)
    return {name: float(rng.uniform(0.1, 0.9)) for name in Metric}


def make_run_result(
    *,
    model_name: str = "ElasticNet",
    dataset_name: str = DEFAULT_DATASET_NAME,
    fold_index: int = 0,
    fold_id: str | None = None,
    split_mode: str = DEFAULT_SPLIT_MODE,
    n_pairs: int = DEFAULT_N_PAIRS,
    n_samples: int = DEFAULT_N_SAMPLES,
    n_drugs: int = DEFAULT_N_DRUGS,
    metrics: dict[str, float] | None = None,
    best_hyperparameters: dict[str, Any] | None = None,
    execution: dict[str, Any] | None = None,
    randomization: tuple[str, str] | None = None,
    robustness_repeat: int | None = None,
    test_study: str | None = None,
    measure: str = DEFAULT_MEASURE,
    seed: int | None = None,
) -> RunResult:
    """Build one fold of predictions for a model.

    Sample and drug ids cycle independently, so pairs are unique when ``n_pairs <= n_samples * n_drugs`` and the
    counts are coprime. ``fold_id`` defaults to ``fold_{fold_index}``, which ``normalize()`` matches on; ``seed``
    defaults to ``fold_index``. Set *robustness_repeat* or *randomization*, a ``(mode, view)`` pair, to make an
    experiment report ``has_robustness`` / ``has_randomization``.
    """
    effective_seed = fold_index if seed is None else seed
    rng = np.random.default_rng(effective_seed)
    ground_truth = rng.normal(size=n_pairs)
    predictions = ground_truth + rng.normal(scale=0.3, size=n_pairs)

    identity = RunIdentity(
        model_name=model_name,
        dataset_name=dataset_name,
        split_mode=split_mode,
        fold_index=fold_index,
        fold_id=f"fold_{fold_index}" if fold_id is None else fold_id,
        randomization=None if randomization is None else make_randomization(*randomization),
        robustness_repeat=robustness_repeat,
        measure=measure,
        test_study=test_study,
    )
    return RunResult(
        identity=identity,
        predictions=predictions,
        ground_truth=ground_truth,
        sample_ids=np.array([f"CL_{i % n_samples}" for i in range(n_pairs)]),
        drug_ids=np.array([f"D_{i % n_drugs}" for i in range(n_pairs)]),
        best_hyperparameters=dict(best_hyperparameters if best_hyperparameters is not None else {"alpha": 0.1}),
        metrics=make_metrics(seed=effective_seed) if metrics is None else dict(metrics),
        execution=dict(execution or {}),
    )


def make_trial_result(n_pairs: int = 4) -> TrialResult:
    """Build one hyperparameter trial whose predictions are *n_pairs* zeros."""
    return TrialResult(
        hyperparameters={"alpha": 0.1},
        metrics={"MSE": 0.3},
        optimization_metric="MSE",
        predictions=np.zeros(n_pairs),
    )


def make_run_failure(
    model_name: str = "ElasticNet",
    fold_index: int = 0,
    randomization: tuple[str, str] | None = None,
    robustness_repeat: int | None = None,
    error_type: str = "RuntimeError",
    message: str = "boom",
) -> RunFailure:
    """Build the record of one failed run."""
    identity = RunIdentity(
        model_name=model_name,
        dataset_name=DEFAULT_DATASET_NAME,
        split_mode=DEFAULT_SPLIT_MODE,
        fold_index=fold_index,
        randomization=None if randomization is None else make_randomization(*randomization),
        robustness_repeat=robustness_repeat,
    )
    return RunFailure(identity=identity, error_type=error_type, message=message)


def make_model_result(
    *,
    model_name: str = "ElasticNet",
    dataset_name: str = DEFAULT_DATASET_NAME,
    n_folds: int = DEFAULT_N_FOLDS,
    split_mode: str = DEFAULT_SPLIT_MODE,
    n_pairs: int = DEFAULT_N_PAIRS,
) -> ModelResult:
    """Build one model's ``n_folds`` runs."""
    return ModelResult(
        [
            make_run_result(
                model_name=model_name,
                dataset_name=dataset_name,
                fold_index=fold_index,
                split_mode=split_mode,
                n_pairs=n_pairs,
            )
            for fold_index in range(n_folds)
        ]
    )


def make_experiment_result(
    *,
    n_models: int = DEFAULT_N_MODELS,
    n_folds: int = DEFAULT_N_FOLDS,
    model_names: tuple[str, ...] | None = None,
    dataset_name: str = DEFAULT_DATASET_NAME,
    split_mode: str = DEFAULT_SPLIT_MODE,
    n_pairs: int = DEFAULT_N_PAIRS,
    with_randomization: bool = False,
    with_robustness: bool = False,
) -> ExperimentResult:
    """Build an experiment with equal fold counts across models.

    Names beyond :data:`DEFAULT_MODEL_NAMES` are ``Model_{i}``; put :data:`REFERENCE_MODEL` first in *model_names* if
    the caller will ``normalize()``.
    """
    names = _resolve_model_names(n_models) if model_names is None else model_names

    runs = [
        make_run_result(
            model_name=name,
            dataset_name=dataset_name,
            fold_index=fold_index,
            split_mode=split_mode,
            n_pairs=n_pairs,
            seed=model_index * 100 + fold_index,
            robustness_repeat=fold_index if with_robustness else None,
            randomization=("SVRC", "gene_expression") if with_randomization else None,
        )
        for model_index, name in enumerate(names)
        for fold_index in range(n_folds)
    ]
    return ExperimentResult(runs)


def _resolve_model_names(n_models: int) -> tuple[str, ...]:
    if n_models <= len(DEFAULT_MODEL_NAMES):
        return DEFAULT_MODEL_NAMES[:n_models]
    extra = tuple(f"Model_{i}" for i in range(len(DEFAULT_MODEL_NAMES), n_models))
    return DEFAULT_MODEL_NAMES + extra
