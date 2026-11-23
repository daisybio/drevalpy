"""Top-level pipeline orchestrating models x folds x randomization.

Stress tests do not tune: every randomized dataset and every robustness fold is fitted with the
best hyperparameters of the original dataset on the original fold of the same index, so a stress
run differs from its original run only in the data. The loop runs the original fold before its
robustness copies, and the original dataset before its randomizations, so the original has always
finished before its variants start; when it failed, the variants are recorded as failures.

With an ``output_dir``, every run is saved through a :class:`~drevalpy.types.results._store.RunStore` as soon as
it finishes, and a run that is already saved is loaded instead of fitted, so a killed experiment resumes where it
stopped. A loaded original run hands its best hyperparameters to its variants as a fitted one does. The store
compares the :func:`_settings` of the experiment with those the directory was started with; the dataset is identified
by its name and measure only, not by its content.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import partial
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from rich.markup import escape

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data import CurveQuality, split
from drevalpy.data._resolve import resolve_dataset
from drevalpy.errors import InvalidInputError, OriginalRunFailedError
from drevalpy.execution._execution import check_mode_supported
from drevalpy.execution._fit import fit
from drevalpy.execution._randomization import randomization
from drevalpy.execution._robustness import robustness
from drevalpy.log import get_logger
from drevalpy.models.config.immutable import thaw_value
from drevalpy.models.spec import ModelSpec
from drevalpy.models.tuning import Tuning
from drevalpy.registry.splitter import canonical
from drevalpy.types import Dataset, Fold
from drevalpy.types.enums import RandomizationType
from drevalpy.types.results import ExperimentResult, RunResult
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results._store import RunStore
from drevalpy.types.results.failure import ExperimentFailedError, RunFailure

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer

logger = get_logger(__name__)

_T = TypeVar("_T")


def _check_arguments(models: list[ModelSpec], split_mode: str, on_error: str, n_jobs: int) -> None:
    """Reject arguments ``experiment`` cannot run with, before any data is loaded.

    :param models: The models; ``ModelSpec`` values with unique names that *split_mode* can score.
    :param split_mode: The split mode.
    :param on_error: ``"record"`` or ``"raise"``.
    :param n_jobs: Checked by ``check_n_jobs``.
    :raises TypeError: If a model is not a ``ModelSpec``.
    :raises InvalidInputError: If two models share a name or *on_error* is unknown.
    """
    check_n_jobs(n_jobs)
    if on_error not in ("record", "raise"):
        raise InvalidInputError(f"on_error must be 'record' or 'raise', got {on_error!r}")
    if any(not isinstance(model, ModelSpec) for model in models):
        raise TypeError("experiment() expects ModelSpec values")
    if len({model.name for model in models}) != len(models):
        raise InvalidInputError("Model names must be unique within an experiment")
    for model in models:
        check_mode_supported(model, split_mode)


def _identity(model_name: str, dataset_name: str, fold: Fold, randomization: tuple[str, str] | None) -> RunIdentity:
    """Return the identity of *model_name*'s run on *fold*, before it is fitted (so without provenance)."""
    split_mode = canonical(fold.metadata.get("split_mode", ""))
    return RunIdentity.from_fold(model_name, dataset_name, split_mode, fold.metadata, randomization)


def _record(failures: list[RunFailure], error: Exception, identity: RunIdentity) -> None:
    """Log *error* as the failure of the run with *identity* and append it to *failures*."""
    failure = RunFailure.from_exception(error, identity)
    logger.warning("Run failed, continuing: %s", escape(str(failure)))
    failures.append(failure)


def _attempt(
    call: Callable[[], _T], on_error: str, failures: list[RunFailure], identities: Sequence[RunIdentity]
) -> _T | None:
    """Return the result of *call*; when it raises, re-raise under ``on_error="raise"``, else record a failure.

    :param call: The work to do.
    :param on_error: ``"record"`` or ``"raise"``.
    :param failures: The failures of the experiment, appended to when *call* raises.
    :param identities: The runs that fail when *call* raises; one failure is recorded for each.
    :returns: The result of *call*, or ``None`` when it raised and the failures were recorded.
    :raises Exception: The error of *call*, under ``on_error="raise"``.
    """
    try:
        return call()
    except Exception as error:
        if on_error == "raise":
            raise
        for identity in identities:
            _record(failures, error, identity)
        return None


def _fit_run(spec: ModelSpec, dataset: Dataset, fold: Fold, **settings: Any) -> RunResult:
    r"""Fit *spec* on *fold* and return the run, without the fitted model.

    :param spec: The model, with the best hyperparameters of its original run for a stress-test run.
    :param dataset: The original dataset or a randomized copy.
    :param fold: An original fold or a robustness copy.
    :param \**settings: The keyword arguments of :func:`~drevalpy.execution._fit.fit`.
    :returns: The run.
    """
    return fit(spec, dataset, fold, **settings)[1]


def _load_or_fit(
    identity: RunIdentity,
    call: Callable[[], RunResult] | None,
    store: RunStore | None,
    on_error: str,
    failures: list[RunFailure],
) -> RunResult | None:
    """Return the saved run with *identity*, else fit it with *call* and save it.

    :param identity: Identity of the run, before it is fitted.
    :param call: Fits the run; ``None`` for a stress-test run whose original run failed, which is recorded as skipped.
    :param store: Where saved runs are loaded from and new runs saved to, or ``None``.
    :param on_error: ``"record"`` or ``"raise"``.
    :param failures: The failures of the experiment, appended to when the run fails or is skipped.
    :returns: The run, or ``None`` when it failed or was skipped.
    """
    result = store.load(identity) if store is not None else None
    if result is not None:
        return result
    if call is None:
        message = f"the original run of fold {identity.fold_index} failed, so this stress-test run was skipped"
        _record(failures, OriginalRunFailedError(message), identity)
        return None
    result = _attempt(call, on_error, failures, [identity])
    if result is not None and store is not None:
        store.save(result)
    return result


def _model_runs(
    model: ModelSpec,
    datasets: Sequence[Dataset],
    fold_groups: Sequence[Sequence[Fold]],
    tuning: Tuning | None,
    fit_run: Callable[..., RunResult],
    store: RunStore | None,
    on_error: str,
    failures: list[RunFailure],
) -> list[RunResult]:
    """Load or fit every run of *model*: each original run, then its stress tests with its best hyperparameters.

    :param model: The model.
    :param datasets: The original dataset, then its randomized copies.
    :param fold_groups: Each original fold, then its robustness copies.
    :param tuning: The tuning of the original runs.
    :param fit_run: Fits ``(model, dataset, fold, tuning=...)`` into a run.
    :param store: Where saved runs are loaded from and new runs saved to, or ``None``.
    :param on_error: ``"record"`` or ``"raise"``.
    :param failures: The failures of the experiment, appended to for every run that fails or is skipped.
    :returns: The runs that were loaded or fitted.
    """
    runs: list[RunResult] = []
    name, dataset_name = model.name, datasets[0].name
    for group in fold_groups:
        pairs = product(group, datasets)
        # The first pair is the original dataset on the original fold, and the only one tuned.
        fold, run_ds = next(pairs)
        call = partial(fit_run, model, run_ds, fold, tuning=tuning)
        original = _load_or_fit(_identity(name, dataset_name, fold, None), call, store, on_error, failures)
        stress_spec = None
        if original is not None:
            runs.append(original)
            stress_spec = model.with_hyperparameters(original.best_hyperparameters, check_values=False)
        # Every other pair is a stress test, fitted with the best hyperparameters of the original run.
        for fold, run_ds in pairs:
            call = None if stress_spec is None else partial(fit_run, stress_spec, run_ds, fold, tuning=None)
            identity = _identity(name, dataset_name, fold, run_ds.randomization)
            result = _load_or_fit(identity, call, store, on_error, failures)
            if result is not None:
                runs.append(result)
    return runs


def _finish(store: RunStore | None, runs: list[RunResult], failures: list[RunFailure]) -> ExperimentResult:
    """Record the failures in *store* and return the experiment.

    :param store: The store of the experiment, or ``None``.
    :param runs: The runs that were loaded or fitted.
    :param failures: The runs that failed or were skipped.
    :returns: The runs and failures as one experiment.
    :raises ExperimentFailedError: If there are failures and no run finished.
    """
    if store is not None:
        store.finish(failures)
    if failures and not runs:
        raise ExperimentFailedError(failures)
    return ExperimentResult(runs, failures)


def _settings(
    models: Sequence[ModelSpec],
    dataset: Dataset,
    response_transformation: ResponseTransformer | None,
    quality: CurveQuality,
    **arguments: Any,
) -> dict[str, Any]:
    r"""Return the arguments of ``experiment`` that decide its results, as the JSON that ``metadata.json`` records.

    :param models: The models, recorded by name, configuration and hyperparameters.
    :param dataset: The dataset, recorded by its name and measure only.
    :param response_transformation: Recorded by its class name and ``get_params``.
    :param quality: Recorded by ``to_metadata``.
    :param \**arguments: The other result-deciding arguments of ``experiment``, with their defaults resolved.
    :returns: Plain JSON values; a value without a JSON form is recorded as its ``str``.
    """
    transformation = None
    if response_transformation is not None:
        transformation = {
            "class": type(response_transformation).__name__,
            "params": response_transformation.get_params(deep=False),
        }
    settings = {
        "models": [
            {
                "name": model.name,
                "config": model.config.model_dump(mode="json"),
                "hyperparameters": thaw_value(model.hyperparameters),
            }
            for model in models
        ],
        "dataset": {"name": dataset.name, "measure": dataset.measure},
        "response_transformation": transformation,
        "quality": quality.to_metadata(),
        **arguments,
    }
    return json.loads(json.dumps(settings, default=str))


def experiment(
    models: list[ModelSpec],
    dataset: Dataset | str | Sequence[Dataset | str],
    split_mode: str,
    randomization_modes: list[str] | None = None,
    randomization_type: RandomizationType = RandomizationType.PERMUTATION,
    tuning: Tuning | None = Tuning(),
    robustness_repeats: int = 0,
    randomization_random_state: int | None = None,
    seed: int = 42,
    response_transformation: ResponseTransformer | None = None,
    quality: CurveQuality | None = None,
    measure: str | None = None,
    wandb_project: str | None = None,
    on_error: Literal["record", "raise"] = "record",
    n_jobs: int = 1,
    n_splits: int = 5,
    validation_ratio: float = 0.1,
    output_dir: str | None = None,
    overwrite: bool = False,
) -> ExperimentResult:
    """Run the full experiment pipeline.

    Raises ``InvalidInputError`` before the dataset is loaded if ``on_error`` is neither ``"record"`` nor ``"raise"``,
    ``n_jobs`` is neither positive nor ``-1``, two models share a name, or *split_mode* cannot score a model (such as
    a single-drug model under LDO), and ``ExperimentFailedError`` if ``on_error="record"`` and no run produced a
    result.

    :param models: Named model specifications to evaluate.
    :param dataset: Dataset object or name to load, or a sequence of them to concatenate into one
        cross-study dataset (see ``drevalpy.data.concat``). A sequence of one is used as it is.
    :param split_mode: Split mode (LPO, LSO, LDO, LTO, LStO).
    :param randomization_modes: Optional randomization modes (SVRC, SVCC, SVRD, SVCD).
    :param randomization_type: How to replace the view.
    :param tuning: Hyperparameter search of each model; ``None`` fits each recipe's own values. Only the original
        dataset on each original fold is tuned; its randomized datasets and robustness folds reuse the best
        hyperparameters found there.
    :param robustness_repeats: Robustness repeats per fold (0 = none).
    :param randomization_random_state: Root seed for reproducible feature randomization; defaults to ``seed``.
    :param seed: Root seed driving the splits, the HPO and randomization defaults, and every model fit.
    :param response_transformation: Optional unfitted response transformation, cloned for every fit. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param quality: Curve-quality rule passed to the splitter; ``None`` means ``CurveQuality.default()``.
    :param measure: Response measure to train and score on: ``pEC50`` or any response layer of the dataset, such
        as ``AUC`` (see :meth:`~drevalpy.types.data.dataset.Dataset.with_measure`). ``None``
        keeps the dataset's measure, which is ``LN_IC50`` unless it was set (``pEC50`` for a dataset without an
        ``LN_IC50`` layer).
    :param wandb_project: Weights & Biases project to log to; ``None`` disables tracking.
    :param on_error: ``"record"`` keeps going when a run raises, logs a warning and stores a ``RunFailure`` on
        the result; ``"raise"`` re-raises the first error. ``KeyboardInterrupt`` always propagates.
    :param n_jobs: Number of worker processes a single-drug model fits its per-drug models in, during tuning and in
        every final fit; ``-1`` uses all CPUs. Results are identical for every value, and other models ignore it.
    :param n_splits: Number of CV folds the splitter makes; the k-fold splitters reject fewer than 2. LStO
        ignores it and makes one fold per study.
    :param validation_ratio: Fraction of each fold's training groups the splitter holds out for validation, which
        tuning scores on and models that stop early watch; such a model needs at least two validation groups.
    :param output_dir: Directory to save the results in, laid out as :doc:`/reference/results` describes. Each run
        is saved as soon as it finishes, and a run that is already saved there by a run with the same settings (every
        argument that can change a result; the dataset by its name and measure) is loaded instead of fitted, so a
        killed run resumes. Failures are saved only at the end, and a resumed run retries them. ``None`` saves
        nothing. A directory that holds files but no drevalpy experiment raises ``OutputDirectoryConflictError``.
    :param overwrite: Delete the experiment in *output_dir* first (its ``metadata.json``, ``failures.json`` and model
        directories; other files stay) and start again. Without it, an *output_dir* that holds runs made with other
        settings raises ``OutputDirectoryConflictError``.
    :returns: ExperimentResult grouping all model results, with the recorded failures.
    """
    _check_arguments(models, split_mode, on_error, n_jobs)
    ds = resolve_dataset(dataset)
    if measure is not None:
        ds = ds.with_measure(measure)
    split_mode = canonical(split_mode)
    quality = quality or CurveQuality.default()
    randomization_modes = randomization_modes or []
    randomization_random_state = seed if randomization_random_state is None else randomization_random_state

    store = None
    if output_dir is not None:
        settings = _settings(
            models,
            ds,
            response_transformation,
            quality,
            split_mode=split_mode,
            n_splits=n_splits,
            validation_ratio=validation_ratio,
            randomization_modes=randomization_modes,
            randomization_type=randomization_type,
            randomization_random_state=randomization_random_state,
            robustness_repeats=robustness_repeats,
            tuning=tuning.to_metadata(seed) if tuning else None,
            seed=seed,
        )
        store = RunStore.open(output_dir, settings, overwrite=overwrite)
    folds = split(
        ds, split_mode, n_splits=n_splits, validation_ratio=validation_ratio, random_state=seed, quality=quality
    )

    fit_run = partial(
        _fit_run, response_transformation=response_transformation, seed=seed, wandb_project=wandb_project, n_jobs=n_jobs
    )
    # Each original fold, then its robustness copies.
    fold_groups = [[fold, *robustness(fold, robustness_repeats)] for fold in folds]
    runs: list[RunResult] = []
    failures: list[RunFailure] = []
    for model in models:
        build = partial(
            randomization,
            model,
            ds,
            randomization_modes,
            randomization_type=randomization_type,
            random_state=randomization_random_state,
        )
        every_run = [_identity(model.name, ds.name, fold, None) for group in fold_groups for fold in group]
        randomized = _attempt(build, on_error, failures, every_run) or []
        runs += _model_runs(model, [ds, *randomized], fold_groups, tuning, fit_run, store, on_error, failures)

    return _finish(store, runs, failures)
