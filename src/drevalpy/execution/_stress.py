"""The hand-off from an original run to its stress-test runs.

A stress-test run (a randomized dataset or a robustness copy of the fold) is not tuned: it reuses the best
hyperparameters of the original run of the same model on the same fold, so it differs from that run only in the data.
:func:`stress_spec` is the one place that hand-off happens: :func:`drevalpy.run` calls it for ``original=``, and
:func:`drevalpy.experiment` reaches it through ``run``.
"""

from __future__ import annotations

from drevalpy.errors import InvalidInputError
from drevalpy.models.spec import ModelSpec
from drevalpy.types import Fold
from drevalpy.types.results import RunResult


def stress_spec(model: ModelSpec, original: RunResult, fold: Fold) -> ModelSpec:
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
