"""The :class:`Tuning` value: which metric a hyperparameter search optimizes, its trials and its sampler seed."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from drevalpy.evaluation import Metric


class Tuning(BaseModel):
    """Hyperparameter search of a run; ``tuning=None`` fits the recipe's own values instead.

    A model without a search space fits its recipe's values whatever the tuning. Fewer than one trial is
    rejected: turn tuning off with ``tuning=None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Validation metric the search optimizes, in the metric's own direction.
    metric: Metric = Metric.RMSE
    #: Number of Optuna trials.
    n_trials: int = Field(16, ge=1)
    #: Seed of the Optuna sampler; ``None`` takes the root seed of the run.
    seed: int | None = None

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
        return {**self.model_dump(mode="json"), "seed": self.sampler_seed(root)}
