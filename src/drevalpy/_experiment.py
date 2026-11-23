"""Top-level pipeline: :func:`experiment` runs, in one process, the steps a pipeline runs as separate jobs.

Its body is those steps in order, each the public function of the same name as a ``drevalpy`` command: ``split``,
``robustness``, per model ``randomization``, ``run`` for each original run, ``run(original=...)`` for each stress test
and ``aggregate``. ``describe`` is no step of an experiment, because a pipeline uses it only to route its jobs to CPU
or GPU nodes.

What a workflow manager does for separate jobs, ``experiment`` does itself, each in one place:

- **Resume** (Nextflow's ``-resume``): each run is ``store.load(identity) or store.save(run(...))``. With an
  ``output_dir``, the :class:`~drevalpy.types.results._store.RunStore` saves every run as soon as it finishes and
  loads a saved run instead of fitting it, so a killed experiment resumes where it stopped. A loaded original run
  hands its best hyperparameters to its stress tests as a fitted one does. The store compares the :func:`_settings`
  of the experiment with those the directory was started with; the dataset is identified by its name and measure
  only, not by its content.
- **Error strategy** (``errorStrategy``): :func:`_recorded` logs a failure under ``OnError.RECORD``, records it as a
  :class:`~drevalpy.types.results.failure.RunFailure` and goes on; under ``OnError.RAISE`` the first error is
  re-raised. Failures are saved only at the end, so a resumed experiment retries them. When ``randomization`` fails,
  one failure is recorded for each fold of the model and the original dataset still runs.
- **Dataflow** (a job starts once its inputs exist): the original run of a fold is made before its stress tests, and
  when it failed, :func:`_succeeded` fails each of them with ``OriginalRunFailedError`` instead of fitting it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import islice, product
from typing import TYPE_CHECKING, Any

from rich.markup import escape

from drevalpy._aggregate import aggregate
from drevalpy._run import run
from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data import CurveQuality, split
from drevalpy.data._resolve import resolve_dataset
from drevalpy.errors import InvalidInputError, OriginalRunFailedError
from drevalpy.execution._execution import check_mode_supported
from drevalpy.execution._randomization import randomization
from drevalpy.execution._robustness import robustness
from drevalpy.log import get_logger
from drevalpy.models.config.immutable import thaw_value
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.models.tuning import Tuning
from drevalpy.registry.splitter import canonical
from drevalpy.types import Dataset, Fold
from drevalpy.types.enums import OnError, RandomizationMode, RandomizationType
from drevalpy.types.results import ExperimentResult, RunResult
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results._store import RunStore
from drevalpy.types.results.failure import ExperimentFailedError, RunFailure

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer

logger = get_logger(__name__)


def _identity(model: ModelSpec, dataset: Dataset, fold: Fold) -> RunIdentity:
    """Return the identity of *model*'s run on *dataset* and *fold*, before it is fitted (so without provenance)."""
    split_mode = canonical(fold.metadata.get("split_mode", ""))
    return RunIdentity.from_fold(model.name, dataset.name, split_mode, fold.metadata, dataset.randomization)


@contextmanager
def _recorded(on_error: OnError, failures: list[RunFailure], identities: Sequence[RunIdentity]) -> Iterator[None]:
    """Record an error of the block as the failure of each run in *identities*, unless *on_error* is ``RAISE``.

    :param on_error: ``OnError.RECORD`` logs and records the error and leaves the block; ``OnError.RAISE`` re-raises.
    :param failures: The failures of the experiment, appended to.
    :param identities: The runs that fail with an error of the block.
    :yields: Once, to run the block.
    :raises Exception: The error of the block, under ``OnError.RAISE``.
    """
    try:
        yield
    except Exception as error:
        if on_error is OnError.RAISE:
            raise
        for identity in identities:
            failure = RunFailure.from_exception(error, identity)
            logger.warning("Run failed, continuing: %s", escape(str(failure)))
            failures.append(failure)


def _succeeded(original: RunResult | None, fold: Fold) -> RunResult:
    """Return the original run a stress test of *fold* reuses the hyperparameters of.

    :param original: The original run, or ``None`` when it failed.
    :param fold: The fold of the stress test.
    :returns: *original*.
    :raises OriginalRunFailedError: If *original* is ``None``.
    """
    if original is None:
        fold_index = fold.metadata.get("fold_index", 0)
        raise OriginalRunFailedError(
            f"the original run of fold {fold_index} failed, so this stress-test run was skipped"
        )
    return original


def _check_arguments(models: list[ModelSpec], split_mode: str, n_jobs: int) -> None:
    """Reject arguments ``experiment`` cannot run with, before any data is loaded.

    :param models: The models; ``ModelSpec`` values with unique names that *split_mode* can score.
    :param split_mode: The split mode.
    :param n_jobs: Checked by ``check_n_jobs``.
    :raises InvalidInputError: If two models share a name.
    """
    check_n_jobs(n_jobs)
    if len({model.name for model in models}) != len(models):
        raise InvalidInputError("Model names must be unique within an experiment")
    for model in models:
        check_mode_supported(model, split_mode)


def _settings(
    models: Sequence[ModelSpec],
    dataset: Dataset,
    response_transformation: ResponseTransformer | None,
    quality: CurveQuality,
    tuning: Tuning | None,
    **arguments: Any,
) -> dict[str, Any]:
    r"""Return the arguments of ``experiment`` that decide its results, as the JSON that ``metadata.json`` records.

    :param models: The models, recorded by name, configuration and hyperparameters.
    :param dataset: The dataset, recorded by its name and measure only.
    :param response_transformation: Recorded by its class name and ``get_params``.
    :param quality: Recorded by ``to_metadata``.
    :param tuning: Recorded by ``to_metadata`` with the root seed ``arguments["seed"]``, or as ``None``.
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
        "tuning": None if tuning is None else tuning.to_metadata(arguments["seed"]),
        **arguments,
    }
    return json.loads(json.dumps(settings, default=str))


# The body is the pipeline's steps in order; splitting it to meet the complexity limit would hide them.
def experiment(  # complexipy: ignore
    models: Sequence[ModelSpec | str],
    dataset: Dataset | str | Sequence[Dataset | str],
    split_mode: str,
    *,
    randomization_modes: Sequence[RandomizationMode | str] = (),
    randomization_type: RandomizationType = RandomizationType.PERMUTATION,
    tuning: Tuning | None = Tuning(),
    robustness_repeats: int = 0,
    seed: int = 42,
    response_transformation: ResponseTransformer | None = None,
    quality: CurveQuality | None = None,
    wandb_project: str | None = None,
    on_error: OnError | str = OnError.RECORD,
    n_jobs: int = 1,
    n_splits: int = 5,
    validation_ratio: float = 0.1,
    output_dir: str | None = None,
    overwrite: bool = False,
) -> ExperimentResult:
    """Run the full experiment pipeline.

    Raises ``InvalidInputError`` before the dataset is loaded if ``n_jobs`` is neither positive nor ``-1``, two models
    share a name, or *split_mode* cannot score a model (such as a single-drug model under LDO). An unknown *on_error*
    or *randomization_modes* value raises ``ValueError`` before the dataset is loaded.

    :param models: The models to evaluate: model recipes, or zoo names or recipe strings of them.
    :param dataset: Dataset object or name to load, or a sequence of them to concatenate into one
        cross-study dataset (see ``drevalpy.data.concat``). A sequence of one is used as it is.
    :param split_mode: Split mode (LPO, LSO, LDO, LTO, LStO).
    :param randomization_modes: Randomization modes (SVRC, SVCC, SVRD, SVCD); a string is looked up as a
        ``RandomizationMode``.
    :param randomization_type: How to replace the view.
    :param tuning: Hyperparameter search of each model; ``None`` fits each recipe's own values. Only the original
        dataset on each original fold is tuned; its randomized datasets and robustness folds reuse the best
        hyperparameters found there.
    :param robustness_repeats: Robustness repeats per fold (0 = none).
    :param seed: Root seed driving the splits, the HPO, feature randomization, and every model fit.
    :param response_transformation: Optional unfitted response transformation, cloned for every fit. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param quality: Curve-quality rule passed to the splitter; ``None`` means ``CurveQuality.default()``.
    :param wandb_project: Weights & Biases project to log to; ``None`` disables tracking.
    :param on_error: ``OnError.RECORD`` keeps going when a run raises, logs a warning and stores a ``RunFailure`` on
        the result; ``OnError.RAISE`` re-raises the first error. A string is looked up as an ``OnError``.
        ``KeyboardInterrupt`` always propagates.
    :param n_jobs: Number of worker processes a single-drug model fits its per-drug models in, during tuning and in
        every final fit; ``-1`` uses all CPUs. Results are identical for every value, and other models ignore it.
    :param n_splits: Number of CV folds the splitter makes; the k-fold splitters reject fewer than 2. LStO
        ignores it and makes one fold per study.
    :param validation_ratio: Fraction of each fold's training groups the splitter holds out for validation, which
        tuning scores on and models that stop early watch; such a model needs at least two validation groups.
    :param output_dir: Directory to save the results in, laid out as :doc:`/reference/results` describes. Each run
        is saved as soon as it finishes, and a run that an experiment with the same settings (every argument that can
        change a result; the dataset by its name and measure) already saved there is loaded instead of fitted, so a
        killed experiment resumes. Failures are saved only at the end, and a resumed experiment retries them. ``None``
        saves nothing. A directory that holds files but no drevalpy experiment raises ``OutputDirectoryConflictError``.
    :param overwrite: Delete the experiment in *output_dir* first (its ``metadata.json``, ``failures.json`` and model
        directories; other files stay) and start again. Without it, an *output_dir* that holds runs made with other
        settings raises ``OutputDirectoryConflictError``.
    :returns: ExperimentResult grouping all model results, with the recorded failures.
    :raises ExperimentFailedError: If ``on_error=OnError.RECORD`` and no run produced a result.
    """
    on_error = OnError(on_error)
    randomization_modes = [RandomizationMode(mode) for mode in randomization_modes]
    model_specs = [resolve_model(model) for model in models]
    _check_arguments(model_specs, split_mode, n_jobs)
    ds = resolve_dataset(dataset)
    split_mode = canonical(split_mode)
    quality = quality or CurveQuality.default()

    settings = _settings(
        model_specs,
        ds,
        response_transformation,
        quality,
        tuning,
        split_mode=split_mode,
        n_splits=n_splits,
        validation_ratio=validation_ratio,
        randomization_modes=randomization_modes,
        randomization_type=randomization_type,
        robustness_repeats=robustness_repeats,
        seed=seed,
    )
    store = RunStore.open(output_dir, settings, overwrite=overwrite)
    shared = {
        "seed": seed,
        "response_transformation": response_transformation,
        "wandb_project": wandb_project,
        "n_jobs": n_jobs,
    }
    runs: list[RunResult] = []
    failures: list[RunFailure] = []

    # drevalpy split
    folds = split(ds, split_mode, n_splits=n_splits, validation_ratio=validation_ratio, seed=seed, quality=quality)
    # drevalpy robustness: each original fold, then its copies
    groups = [[fold, *robustness(fold, robustness_repeats)] for fold in folds]
    for model in model_specs:
        randomized: list[Dataset] = []
        # drevalpy randomization
        with _recorded(on_error, failures, [_identity(model, ds, fold) for group in groups for fold in group]):
            randomized = randomization(model, ds, randomization_modes, randomization_type=randomization_type, seed=seed)
        for group in groups:
            original = None
            # drevalpy run: the original run, the only one tuned
            identity = _identity(model, ds, group[0])
            with _recorded(on_error, failures, [identity]):
                original = store.load(identity) or store.save(run(model, ds, group[0], tuning=tuning, **shared))
                runs.append(original)
            # drevalpy run --original: every other fold and dataset of the group, with the original's hyperparameters
            for fold, variant in islice(product(group, [ds, *randomized]), 1, None):
                identity = _identity(model, variant, fold)
                with _recorded(on_error, failures, [identity]):
                    original_run = _succeeded(original, fold)
                    runs.append(
                        store.load(identity)
                        or store.save(run(model, variant, fold, tuning=None, original=original_run, **shared))
                    )

    store.finish(failures)
    if failures and not runs:
        raise ExperimentFailedError(failures)
    # drevalpy aggregate
    return aggregate(runs, failures=failures)
