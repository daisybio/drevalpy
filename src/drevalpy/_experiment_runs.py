"""What :func:`~drevalpy.experiment` adds to the pipeline steps: resume, failures and the experiment's settings.

``experiment`` calls the same public steps as separate jobs would (``split``, ``robustness``,
``randomization``, ``run``, ``run(original=...)``, ``aggregate``); :class:`ExperimentRuns` wraps the three that
fit or build something so that they behave as one process needs. ``describe`` is no step of an experiment: a
pipeline uses it only to route its jobs to CPU or GPU nodes.

Stress tests do not tune: a stress-test run is fitted with the best hyperparameters of the original run of the same
model and fold (:func:`~drevalpy.execution._stress.stress_spec`, reached through ``run(original=...)``), so it
differs from its original run only in the data. The original run of a fold is therefore made before its stress
tests, and the original dataset before its randomizations; ``experiment`` runs a fold, then its robustness copies.
When the original run failed, its stress tests are recorded as failures instead of fitted.

With a :class:`~drevalpy.types.results._store.RunStore`, every run is saved as soon as it finishes, and a run that is
already saved is loaded instead of fitted, so a killed experiment resumes where it stopped. A loaded original run
hands its best hyperparameters to its stress tests as a fitted one does. Under ``OnError.RECORD`` a failure is logged
and recorded as a :class:`~drevalpy.types.results.failure.RunFailure` and the experiment goes on; under
``OnError.RAISE`` the first error is re-raised. Failures are saved only at the end, so a resumed experiment retries
them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rich.markup import escape

from drevalpy._aggregate import aggregate
from drevalpy._run import run
from drevalpy.errors import OriginalRunFailedError
from drevalpy.execution._randomization import randomization
from drevalpy.log import get_logger
from drevalpy.models.spec import ModelSpec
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


def _identity(model_name: str, dataset_name: str, fold: Fold, randomization: tuple[str, str] | None) -> RunIdentity:
    """Return the identity of *model_name*'s run on *fold*, before it is fitted (so without provenance)."""
    split_mode = canonical(fold.metadata.get("split_mode", ""))
    return RunIdentity.from_fold(model_name, dataset_name, split_mode, fold.metadata, randomization)


@dataclass
class ExperimentRuns:
    """The runs and failures an experiment collects, and the settings every run is fitted with."""

    store: RunStore | None
    on_error: OnError
    seed: int
    response_transformation: ResponseTransformer | None
    wandb_project: str | None
    n_jobs: int
    runs: list[RunResult] = field(default_factory=list)
    failures: list[RunFailure] = field(default_factory=list)

    def _record(self, error: Exception, identities: Sequence[RunIdentity]) -> None:
        """Log *error* as the failure of each run in *identities* and append the failures.

        :param error: The error a run, or the work that every run in *identities* needs, raised.
        :param identities: The runs that fail with *error*.
        """
        for identity in identities:
            failure = RunFailure.from_exception(error, identity)
            logger.warning("Run failed, continuing: %s", escape(str(failure)))
            self.failures.append(failure)

    def _load_or_fit(self, identity: RunIdentity, fit_run: Callable[[], RunResult] | None) -> RunResult | None:
        """Load the saved run with *identity*, else call *fit_run* and save its run, and add it to the runs.

        :param identity: Identity of the run, before it is fitted.
        :param fit_run: Fits the run; ``None`` for a stress-test run whose original run failed, which is recorded as
            skipped unless it was saved already.
        :returns: The run, or ``None`` when it failed or was skipped.
        :raises Exception: The error of *fit_run*, under ``OnError.RAISE``.
        """
        result = self.store.load(identity) if self.store is not None else None
        if result is None:
            if fit_run is None:
                message = f"the original run of fold {identity.fold_index} failed, so this stress-test run was skipped"
                self._record(OriginalRunFailedError(message), [identity])
                return None
            try:
                result = fit_run()
            except Exception as error:
                if self.on_error is OnError.RAISE:
                    raise
                self._record(error, [identity])
                return None
            if self.store is not None:
                self.store.save(result)
        self.runs.append(result)
        return result

    def _settings(self) -> dict[str, Any]:
        """Return the keyword arguments of ``run`` that every run of the experiment shares."""
        return {
            "seed": self.seed,
            "response_transformation": self.response_transformation,
            "wandb_project": self.wandb_project,
            "n_jobs": self.n_jobs,
        }

    def run(self, model: ModelSpec, dataset: Dataset, fold: Fold, *, tuning: Tuning | None) -> RunResult | None:
        """Load or fit the original run of *model* on *fold*, which is tuned with *tuning*.

        :param model: The model.
        :param dataset: The original dataset.
        :param fold: An original fold.
        :param tuning: The hyperparameter search; ``None`` fits the recipe's own values.
        :returns: The run, or ``None`` when it failed.
        """
        identity = _identity(model.name, dataset.name, fold, None)
        return self._load_or_fit(identity, lambda: run(model, dataset, fold, tuning=tuning, **self._settings()))

    def stress_test(
        self, model: ModelSpec, dataset: Dataset, fold: Fold, original: RunResult | None
    ) -> RunResult | None:
        """Load or fit a stress-test run of *model*, with the best hyperparameters of *original*, untuned.

        :param model: The model.
        :param dataset: The original dataset or a randomized copy.
        :param fold: An original fold or a robustness copy.
        :param original: The original run of *model* on the original fold; ``None`` when that run failed.
        :returns: The run, or ``None`` when it failed or was skipped.
        """
        identity = _identity(model.name, dataset.name, fold, dataset.randomization)
        if original is None:
            return self._load_or_fit(identity, None)
        return self._load_or_fit(
            identity, lambda: run(model, dataset, fold, tuning=None, original=original, **self._settings())
        )

    def randomization(
        self,
        model: ModelSpec,
        dataset: Dataset,
        modes: Sequence[RandomizationMode],
        randomization_type: RandomizationType,
        folds: Sequence[Fold],
    ) -> list[Dataset]:
        """Return the randomized datasets of *model*; when they cannot be built, fail every run of *model*.

        :param model: The model whose views are randomized.
        :param dataset: The original dataset.
        :param modes: The randomization modes.
        :param randomization_type: How to replace a view.
        :param folds: Every original fold and robustness copy; one failure is recorded for each.
        :returns: The randomized datasets, or none when they could not be built, so the original dataset still runs.
        :raises Exception: The error of ``randomization``, under ``OnError.RAISE``.
        """
        try:
            return randomization(model, dataset, modes, randomization_type=randomization_type, seed=self.seed)
        except Exception as error:
            if self.on_error is OnError.RAISE:
                raise
            self._record(error, [_identity(model.name, dataset.name, fold, None) for fold in folds])
            return []

    def aggregate(self) -> ExperimentResult:
        """Record the failures in the store and return the experiment.

        :returns: The runs and failures as one experiment.
        :raises ExperimentFailedError: If there are failures and no run finished.
        """
        if self.store is not None:
            self.store.finish(self.failures)
        if self.failures and not self.runs:
            raise ExperimentFailedError(self.failures)
        return aggregate(self.runs, failures=self.failures)
