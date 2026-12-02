"""The :class:`Tuning` value: which metric a hyperparameter search optimizes, its trials and its sampler seed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric


@dataclass(frozen=True)
class Tuning:
    """Hyperparameter search of a run; ``tuning=None`` fits the recipe's own values instead.

    A model without a search space fits its recipe's values whatever the tuning.
    """

    #: Validation metric the search optimizes, in the metric's own direction.
    metric: Metric = Metric.RMSE
    #: Number of Optuna trials.
    n_trials: int = 16
    #: Seed of the Optuna sampler; ``None`` takes the root seed of the run.
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the number of trials and look the metric up by name.

        :raises InvalidInputError: If *n_trials* is below 1; turn tuning off with ``tuning=None``.
        """
        if self.n_trials < 1:
            raise InvalidInputError(f"n_trials must be at least 1, got {self.n_trials}; use tuning=None to not tune")
        object.__setattr__(self, "metric", Metric(self.metric))

    def sampler_seed(self, root: int) -> int:
        """Return the seed of the Optuna sampler.

        :param root: Root seed of the run.
        :returns: :attr:`seed`, or *root* when it is ``None``.
        """
        return root if self.seed is None else self.seed

    def to_metadata(self, root: int) -> dict[str, Any]:
        """Return the search as the JSON a run and an experiment directory record.

        :param root: Root seed of the run, which resolves a ``None`` :attr:`seed`.
        :returns: The metric name, the number of trials and the sampler seed.
        """
        return {"metric": self.metric.value, "n_trials": self.n_trials, "seed": self.sampler_seed(root)}
