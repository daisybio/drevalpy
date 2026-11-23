"""Single model + single fold execution unit.

:func:`run` is the one path from a model, a dataset and a fold to a ``RunResult``:
``drevalpy.run`` and ``drevalpy run`` both use it. It fits and predicts through
:func:`~drevalpy.execution._fit.fit`, which applies the normalization-reference rule
(``NaiveMeanEffectsPredictor`` trains without the response transformation), so a fold and the same
settings give the same ``RunResult`` whichever entry point ran them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.execution._fit import fit
from drevalpy.models.spec import ModelSpec
from drevalpy.models.tuning import Tuning
from drevalpy.types import Fold
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.results.run import RunResult

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer


def run(
    model_spec: ModelSpec,
    dataset: Dataset,
    fold: Fold,
    *,
    tuning: Tuning | None = Tuning(),
    response_transformation: ResponseTransformer | None = None,
    seed: int = 42,
    measure: str | None = None,
    wandb_project: str | None = None,
    n_jobs: int = 1,
) -> RunResult:
    """Train a single model on a single fold and predict on the test set.

    :param model_spec: Named, unfitted model recipe.
    :param dataset: Full dataset with all features.
    :param fold: The fold to train, tune and test on.
    :param tuning: Hyperparameter tuning settings; ``None`` fits the model's default hyperparameters without tuning.
    :param response_transformation: Optional unfitted response transformation prototype (any sklearn-compatible
        transformer); a clone is fitted per scope and the caller's instance is left untouched. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response, as in
        :func:`drevalpy.experiment`.
    :param seed: Root seed; every HPO run and final fit is seeded from it and the execution identity.
    :param measure: Response measure to train and score on, as for :func:`drevalpy.experiment`. ``None`` takes the
        measure the fold was split on (its ``measure`` metadata), else the dataset's. A fold split on another
        measure is rejected.
    :param wandb_project: Weights & Biases project to log the trials and the final fit to; ``None`` disables
        tracking.
    :param n_jobs: Number of worker processes a single-drug model fits its per-drug models in, during tuning and in the
        final fit; ``-1`` uses all CPUs. The result does not depend on it, and other models ignore it.
    :returns: RunResult with predictions, ground truth, and metrics.
    """
    check_n_jobs(n_jobs)
    measure = measure or fold.metadata.get("measure")
    _, result = fit(
        model_spec,
        dataset if measure is None else dataset.with_measure(measure),
        fold,
        tuning=tuning,
        seed=seed,
        response_transformation=response_transformation,
        wandb_project=wandb_project,
        n_jobs=n_jobs,
    )
    return result
