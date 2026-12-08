"""Model-level result: aggregates RunResults across folds."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from upath import UPath as Path

from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric, evaluate_per_group
from drevalpy.evaluation._grouping import group_labeller
from drevalpy.types.results._store import load_runs, save_runs
from drevalpy.types.results.run import RunResult, metrics_table

if TYPE_CHECKING:
    import pandas as pd

    from drevalpy.evaluation._grouping import GroupBy
    from drevalpy.types.data.dataset import Dataset

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """The runs of one model on one dataset: its ordinary run of each fold and any stress-test runs."""

    runs: list[RunResult]

    def __post_init__(self) -> None:
        """Check that there is a run and that all runs are of one model on one dataset.

        :raises InvalidInputError: If there is no run, or the runs are of several models or datasets.
        """
        if not self.runs:
            raise InvalidInputError("A ModelResult needs at least one run")
        names = {(run.identity.model_name, run.identity.dataset_name) for run in self.runs}
        if len(names) > 1:
            raise InvalidInputError(f"All runs of a ModelResult must share the model and dataset, got: {sorted(names)}")

    @property
    def model_name(self) -> str:
        """Name of the model of the runs."""
        return self.runs[0].identity.model_name

    @property
    def dataset_name(self) -> str:
        """Name of the dataset of the runs."""
        return self.runs[0].identity.dataset_name

    @property
    def transductive(self) -> bool | None:
        """Whether the model is transductive, from its runs' execution records; ``None`` when no run records it.

        :raises InvalidInputError: If some runs record it as transductive and others as inductive.
        """
        values = {run.transductive for run in self.runs} - {None}
        if len(values) > 1:
            raise InvalidInputError(f"The runs of {self.model_name} disagree on whether it is transductive")
        return values.pop() if values else None

    @property
    def n_folds(self) -> int:
        """Number of distinct folds, independent of stress-test variants."""
        return len({run.identity.fold_key for run in self.runs})

    def select_runs(
        self,
        *,
        randomization: tuple[str, str] | Literal["all"] | None = None,
        robustness: int | Literal["all"] | None = None,
    ) -> list[RunResult]:
        """Select runs, defaulting to ordinary runs only.

        :param randomization: The ``(mode, view)`` of one randomization test, ``"all"``, or ``None`` for unrandomized
            data.
        :param robustness: Exact repeat, ``"all"``, or ``None`` for ordinary pair ordering.
        :returns: Matching runs in their original order.
        """
        return [
            run
            for run in self.runs
            if (randomization == "all" or run.identity.randomization_key == randomization)
            and (robustness == "all" or run.identity.robustness_repeat == robustness)
        ]

    @property
    def pooled_predictions(self) -> tuple[np.ndarray, np.ndarray]:
        """Predictions and ground truth of the ordinary runs, each concatenated over the folds.

        :returns: The two aligned arrays, empty when there is no ordinary run.
        """
        runs = self.select_runs()
        if not runs:
            return np.empty(0), np.empty(0)
        return np.concatenate([run.predictions for run in runs]), np.concatenate([run.ground_truth for run in runs])

    @property
    def aggregate_metrics(self) -> pd.DataFrame:
        """Mean and sample standard deviation of each pooled metric across the ordinary runs.

        A fold whose score is undefined (``NaN``) is left out of the metric's mean and standard deviation, and a
        warning names the metric and the number of such folds. The standard deviation has ``ddof=1`` and is ``0``
        for a metric defined in a single fold.

        :returns: One row per metric, in the order the runs name them, with the columns ``mean`` and ``std``.
        """
        import pandas as pd

        runs = self.select_runs()
        undefined = Counter(name for run in runs for name, value in run.metrics.items() if np.isnan(value))
        for name, count in undefined.items():
            logger.warning(
                "%s: %s is undefined in %d of %d folds; averaging the folds where it is defined",
                self.model_name,
                name,
                count,
                len(runs),
            )
        scores = metrics_table(runs)
        return pd.DataFrame({"mean": scores.mean(), "std": scores.std().mask(scores.count() == 1, 0.0)})

    def aggregate_group_metrics(self, group_by: GroupBy, dataset: Dataset | None = None) -> pd.DataFrame:
        """Mean per-group score of each metric within every group of pairs, averaged across folds.

        Each metric of :attr:`aggregate_metrics` that is a registered evaluation metric is scored per run within
        each group of pairs, averaged over the groups where it is defined, and then averaged over the runs where any
        group was defined. :doc:`/reference/metrics` defines the groups and when a score is undefined (``NaN``).

        Raises ``ValueError`` if ``group_by`` is neither built in nor an unambiguous annotation column of
        ``dataset``, or needs a ``dataset`` that was not given.

        :param group_by: ``"drug"``, ``"sample"`` or ``"study"``, or a sample or drug annotation column of
            ``dataset`` such as ``"tissue"`` or ``"ncit_class"`` (``"sample:<column>"`` / ``"drug:<column>"``
            pick the axis). A pair whose annotation is missing, empty or ``"unknown"`` belongs to no group.
        :param dataset: Dataset whose annotations label the pairs; needed only for an annotation grouping.
        :returns: One row per metric with the columns ``mean`` and ``n_groups``, the mean number of groups with a
            defined score per run.
        """
        import pandas as pd

        labels_of = group_labeller(group_by, dataset)
        known = {metric.value for metric in Metric}
        means: list[dict[str, float]] = []
        counts: list[dict[str, int]] = []
        for run in self.select_runs():
            names = [name for name in run.metrics if name in known]
            if not names:
                continue
            scores = evaluate_per_group(run.predictions, run.ground_truth, names, labels=labels_of(run))
            means.append(scores.mean())
            counts.append(scores.n_defined())
        return pd.DataFrame(
            {"mean": pd.DataFrame(means, dtype=float).mean(), "n_groups": pd.DataFrame(counts, dtype=float).mean()}
        )

    def save(self, directory: str | Path) -> None:
        """Save to a directory with one .npz per run, as :doc:`/reference/results` describes.

        A run's file is named after its fold and stress test, so saving again overwrites the same files. Run files
        an earlier save left there for other runs are removed, since :meth:`load` reads every one it finds.

        Two runs with the same fold and stress test raise ``InvalidInputError``.

        :param directory: Output directory path.
        """
        save_runs(Path(directory), self.runs)

    @classmethod
    def load(cls, directory: str | Path, *, with_trials: bool = True) -> ModelResult:
        """Load from a directory saved by ``save()``; the model and dataset names are those of its runs.

        :param directory: Path to the model result directory.
        :param with_trials: Forwarded to :meth:`RunResult.load`; pass ``False`` to skip
            reading the predictions of the tuning trials.
        :returns: Reconstructed ModelResult, its runs ordered by fold, robustness repeat and randomization.
        :raises InvalidInputError: If the directory holds no run file.
        """
        path = Path(directory)
        runs = load_runs(path, with_trials=with_trials)
        if not runs:
            raise InvalidInputError(f"{path} holds no run .npz file")
        return cls(runs)

    def __repr__(self) -> str:
        """Return a formatted summary."""
        lines = [
            "ModelResult",
            f"    Model: {self.model_name}",
            f"    Dataset: {self.dataset_name}",
            f"    Folds: {self.n_folds}",
        ]
        aggregate = self.aggregate_metrics
        if not aggregate.empty:
            lines.append("    Metrics (mean +/- std):")
            for name, row in aggregate.iterrows():
                lines.append(f"        {name}: {row['mean']:.4f} +/- {row['std']:.4f}")
        return "\n".join(lines)
