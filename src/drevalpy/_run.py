"""Single model + single fold execution unit.

:func:`run` is the one path from a model, a dataset and a fold to a ``RunResult``:
``drevalpy.run`` and ``drevalpy run`` both use it. It fits and predicts through
:func:`~drevalpy.execution._fit.fit`, which applies the normalization-reference rule
(``NaiveMeanEffectsPredictor`` trains without the response transformation), so a fold and the same
settings give the same ``RunResult`` whichever entry point ran them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data._resolve import resolve_dataset
from drevalpy.execution._fit import fit
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.models.tuning import Tuning
from drevalpy.types import Fold
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.results.run import RunResult

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer


def run(
    model: ModelSpec | str,
    dataset: Dataset | str | Sequence[Dataset | str],
    fold: Fold,
    *,
    tuning: Tuning | None = Tuning(),
    response_transformation: ResponseTransformer | None = None,
    seed: int = 42,
    wandb_project: str | None = None,
    n_jobs: int = 1,
) -> RunResult:
    """Train a single model on a single fold and predict on the test set.

    :param model: Model recipe or zoo name / recipe string.
    :param dataset: Dataset, or the name or ``.h5mu`` path of one, or several to concatenate. A fold split on another
        response measure (its ``measure`` metadata) trains and scores on that measure.
    :param fold: The fold to train, tune and test on.
    :param tuning: Hyperparameter tuning settings; ``None`` fits the model's default hyperparameters without tuning.
    :param response_transformation: Optional unfitted response transformation prototype (any sklearn-compatible
        transformer); a clone is fitted per scope and the caller's instance is left untouched. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response, as in
        :func:`drevalpy.experiment`.
    :param seed: Root seed; every HPO run and final fit is seeded from it and the execution identity.
    :param wandb_project: Weights & Biases project to log the trials and the final fit to; ``None`` disables
        tracking.
    :param n_jobs: Number of worker processes a single-drug model fits its per-drug models in, during tuning and in the
        final fit; ``-1`` uses all CPUs. The result does not depend on it, and other models ignore it.
    :returns: RunResult with predictions, ground truth, and metrics.
    """
    check_n_jobs(n_jobs)
    model_spec = resolve_model(model)
    ds = resolve_dataset(dataset)
    fold_measure = fold.metadata.get("measure")
    if fold_measure is not None and fold_measure != ds.measure:
        ds = ds.with_measure(fold_measure)
    _, result = fit(
        model_spec,
        ds,
        fold,
        tuning=tuning,
        seed=seed,
        response_transformation=response_transformation,
        wandb_project=wandb_project,
        n_jobs=n_jobs,
    )
    return result
