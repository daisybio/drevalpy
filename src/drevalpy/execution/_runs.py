"""Load or fit every run of an experiment, and collect the runs and failures.

Stress tests do not tune: every randomized dataset and every robustness fold is fitted with the
best hyperparameters of the original dataset on the original fold of the same index, so a stress
run differs from its original run only in the data. :meth:`ExperimentRuns.add_model` runs the
original fold before its robustness copies, and the original dataset before its randomizations, so
the original has always finished before its variants start; when it failed, the variants are
recorded as failures.

With a :class:`~drevalpy.types.results._store.RunStore`, every run is saved as soon as it finishes,
and a run that is already saved is loaded instead of fitted, so a killed experiment resumes where it
stopped. A loaded original run hands its best hyperparameters to its variants as a fitted one does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING

from rich.markup import escape

from drevalpy.errors import OriginalRunFailedError
from drevalpy.execution._fit import fit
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

    def _add(
        self, identity: RunIdentity, spec: ModelSpec | None, dataset: Dataset, fold: Fold, tuning: Tuning | None
    ) -> RunResult | None:
        """Load the saved run with *identity*, else fit it and save it, and add it to the runs.

        :param identity: Identity of the run, before it is fitted.
        :param spec: The model; ``None`` for a stress-test run whose original run failed, which is recorded as skipped.
        :param dataset: The original dataset or a randomized copy.
        :param fold: An original fold or a robustness copy.
        :param tuning: The hyperparameter search; ``None`` for a stress-test run.
        :returns: The run, or ``None`` when it failed or was skipped.
        """
        result = self.store.load(identity) if self.store is not None else None
        if result is None:
            result = self._fit(identity, spec, dataset, fold, tuning)
        if result is not None:
            self.runs.append(result)
        return result

    def _fit(
        self, identity: RunIdentity, spec: ModelSpec | None, dataset: Dataset, fold: Fold, tuning: Tuning | None
    ) -> RunResult | None:
        """Fit the run with *identity* and save it.

        :param identity: Identity of the run, before it is fitted.
        :param spec: The model, or ``None`` to record the run as skipped.
        :param dataset: The original dataset or a randomized copy.
        :param fold: An original fold or a robustness copy.
        :param tuning: The hyperparameter search, or ``None``.
        :returns: The run, or ``None`` when it failed or was skipped.
        :raises Exception: The error of the fit, under ``OnError.RAISE``.
        """
        if spec is None:
            message = f"the original run of fold {identity.fold_index} failed, so this stress-test run was skipped"
            self._record(OriginalRunFailedError(message), [identity])
            return None
        try:
            _, result = fit(
                spec,
                dataset,
                fold,
                tuning=tuning,
                seed=self.seed,
                response_transformation=self.response_transformation,
                wandb_project=self.wandb_project,
                n_jobs=self.n_jobs,
            )
        except Exception as error:
            if self.on_error is OnError.RAISE:
                raise
            self._record(error, [identity])
            return None
        if self.store is not None:
            self.store.save(result)
        return result

    def randomize(
        self,
        model: ModelSpec,
        dataset: Dataset,
        modes: Sequence[RandomizationMode],
        randomization_type: RandomizationType,
        fold_groups: Sequence[Sequence[Fold]],
    ) -> list[Dataset]:
        """Return the randomized datasets of *model*; when they cannot be built, fail every run of *model*.

        :param model: The model whose views are randomized.
        :param dataset: The original dataset.
        :param modes: The randomization modes.
        :param randomization_type: How to replace a view.
        :param fold_groups: Each original fold, then its robustness copies; one failure is recorded for each fold.
        :returns: The randomized datasets, or none when they could not be built, so the original dataset still runs.
        :raises Exception: The error of ``randomization``, under ``OnError.RAISE``.
        """
        try:
            return randomization(model, dataset, modes, randomization_type=randomization_type, random_state=self.seed)
        except Exception as error:
            if self.on_error is OnError.RAISE:
                raise
            self._record(
                error, [_identity(model.name, dataset.name, fold, None) for group in fold_groups for fold in group]
            )
            return []

    def add_model(
        self,
        model: ModelSpec,
        datasets: Sequence[Dataset],
        fold_groups: Sequence[Sequence[Fold]],
        tuning: Tuning | None,
    ) -> None:
        """Add every run of *model*: each original run, then its stress tests with its best hyperparameters.

        :param model: The model.
        :param datasets: The original dataset, then its randomized copies.
        :param fold_groups: Each original fold, then its robustness copies.
        :param tuning: The tuning of the original runs.
        """
        name, dataset_name = model.name, datasets[0].name
        for group in fold_groups:
            pairs = product(group, datasets)
            # The first pair is the original dataset on the original fold, and the only one tuned.
            fold, run_ds = next(pairs)
            original = self._add(_identity(name, dataset_name, fold, None), model, run_ds, fold, tuning)
            stress_spec = None
            if original is not None:
                stress_spec = model.with_hyperparameters(original.best_hyperparameters, check_values=False)
            # Every other pair is a stress test, fitted with the best hyperparameters of the original run.
            for fold, run_ds in pairs:
                self._add(_identity(name, dataset_name, fold, run_ds.randomization), stress_spec, run_ds, fold, None)

    def finish(self) -> ExperimentResult:
        """Record the failures in the store and return the experiment.

        :returns: The runs and failures as one experiment.
        :raises ExperimentFailedError: If there are failures and no run finished.
        """
        if self.store is not None:
            self.store.finish(self.failures)
        if self.failures and not self.runs:
            raise ExperimentFailedError(self.failures)
        return ExperimentResult(self.runs, self.failures)
