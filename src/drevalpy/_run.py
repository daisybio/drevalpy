"""Train one model on one fold: ``drevalpy.run`` and the ``drevalpy run`` command.

:func:`run` resolves its inputs and calls :func:`~drevalpy.execution._fit.fit`, the fit every entry point shares, so a
fold and the same settings give the same ``RunResult`` from ``run`` as from ``drevalpy.experiment``, which calls
:func:`run` for each of its runs.

A stress-test run (a randomized dataset or a robustness copy of the fold) is not tuned: it reuses the best
hyperparameters of the original run of the same model on the same fold, so it differs from that run only in the data.
:func:`_stress_spec` is the one place that hand-off happens; :func:`drevalpy.experiment` reaches it through ``run``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.data.splitters._split import DEFAULT_SEED
from drevalpy.errors import InvalidInputError
from drevalpy.execution._fit import fit
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.models.tuning import Tuning
from drevalpy.types import Fold
from drevalpy.types.results.run import RunResult

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer


def run(
    model: ModelSpec | str,
    dataset: DatasetLike,
    fold: Fold,
    *,
    tuning: Tuning | None = Tuning(),
    response_transformation: ResponseTransformer | None = None,
    seed: int = DEFAULT_SEED,
    wandb_project: str | None = None,
    n_jobs: int = 1,
    original: RunResult | None = None,
) -> RunResult:
    """Train a single model on a single fold and predict on the test set.

    :param model: Model spec, or the zoo name or recipe of one.
    :param dataset: Dataset, or the name or ``.h5mu`` path of one, or several to concatenate. A fold split on another
        response measure trains and scores on that measure, whichever the dataset is set to.
    :param fold: The fold to train, tune and test on.
    :param tuning: The hyperparameter search; ``None`` fits the recipe's own values.
    :param response_transformation: Optional unfitted response transformation prototype (any sklearn-compatible
        transformer); a clone is fitted per scope and the caller's instance is left untouched. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param seed: Root seed; every tuning trial and final fit is seeded from it and the execution identity.
    :param wandb_project: Weights & Biases project to log the trials and the final fit to; ``None`` disables
        tracking.
    :param n_jobs: Number of CPUs the fit may use, during tuning and in the final fit; ``-1`` uses all CPUs. A
        single-drug model fits its per-drug models in that many single-threaded worker processes, every other model
        with that many threads. The result does not depend on it beyond the last bits of a multithreaded sum.
    :param original: The original run of *model* on the original fold, which makes this a stress-test run: *dataset* is
        a randomized copy and *fold* may be a robustness copy. The run is fitted with the best hyperparameters of
        *original* and not tuned, as :func:`drevalpy.experiment` does it. Pass ``tuning=None`` with it.
    :returns: RunResult with predictions, ground truth, and metrics.
    :raises InvalidInputError: If *original* comes with a *tuning*, or is not the original run of *model* on *fold*.
    """
    check_n_jobs(n_jobs)
    if original is not None and tuning is not None:
        raise InvalidInputError(
            "A stress-test run reuses the hyperparameters of its original run and is not tuned: "
            "pass tuning=None together with original"
        )
    model_spec = resolve_model(model)
    if original is not None:
        model_spec = _stress_spec(model_spec, original, fold)
    _, result = fit(
        model_spec,
        resolve_dataset(dataset),
        fold,
        tuning=tuning,
        seed=seed,
        response_transformation=response_transformation,
        wandb_project=wandb_project,
        n_jobs=n_jobs,
    )
    return result


def _stress_spec(model: ModelSpec, original: RunResult, fold: Fold) -> ModelSpec:
    """Return *model* with the best hyperparameters of *original*, after checking it is the original run of *fold*.

    The hyperparameters, and the drug hyperparameters of a single-drug model tuned per drug, are taken as they were
    selected, without validating their values again.

    :param model: The model of the stress-test run.
    :param original: A run of the same model on the original fold, not on a randomized dataset or a robustness copy.
    :param fold: The fold of the stress-test run: the original fold or a robustness copy of it.
    :returns: *model* with the hyperparameters and drug hyperparameters of *original*.
    :raises InvalidInputError: If *original* is of another model, fold index, fold or split mode than *model* and
        *fold*, or is itself a randomized or robustness run; the message names the field.
    """
    expected = {
        "model_name": model.name,
        "fold_index": fold.fold_index,
        "fold_id": fold.digest,
        "split_mode": fold.split_mode,
        "randomization": None,
        "robustness_repeat": None,
    }
    for field, value in expected.items():
        actual = getattr(original.identity, field)
        if actual != value:
            raise InvalidInputError(
                f"original run does not match: its {field} is {actual!r}, expected {value!r}; "
                "a stress-test run needs the original run of the same model and fold"
            )
    return model.with_hyperparameters(original.best_hyperparameters, check_values=False).with_drug_hyperparameters(
        original.drug_hyperparameters, check_values=False
    )
