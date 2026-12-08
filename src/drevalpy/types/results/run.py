"""Run and tuning-trial result dataclasses."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from upath import UPath as Path

from ._identity import RunIdentity

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import pandas as pd

    from drevalpy.evaluation import Metric
    from drevalpy.evaluation._grouping import GroupBy

logger = logging.getLogger(__name__)


@dataclass
class TrialResult:
    """Output of one trial of a run's tuning.

    A trial of a single-drug model, which is tuned per drug, names its drug in ``drug_id``, and its predictions are
    those of the drug's validation pairs; a trial of a multi-drug model has ``drug_id=None``.
    """

    hyperparameters: dict[str, Any]
    metrics: dict[str, float]
    optimization_metric: str
    predictions: np.ndarray
    drug_id: str | None = None

    def __repr__(self) -> str:
        """Return a formatted summary."""
        lines = ["TrialResult"]
        if self.drug_id is not None:
            lines.append(f"    Drug: {self.drug_id}")
        lines.append("    Hyperparameters:")
        for k, v in self.hyperparameters.items():
            lines.append(f"        {k}: {v}")
        lines.append("    Metrics:")
        for k, v in self.metrics.items():
            marker = " *" if k == self.optimization_metric else ""
            lines.append(f"        {k}: {v:.4f}{marker}")
        return "\n".join(lines)


@dataclass
class RunResult:
    """Output of one run: one model trained and evaluated on one fold.

    After :meth:`~drevalpy.types.results.ExperimentResult.normalize` replaces ``predictions``,
    ``ground_truth`` and ``metrics`` by their residuals against the reference model,
    ``raw_metrics`` and ``raw_per_drug_pearson`` keep what the leaderboard needs of the unnormalized
    predictions (pooled metrics, mean per-drug Pearson); before, they are empty and ``None``.

    ``best_hyperparameters`` holds the values the model was fitted with. A single-drug model tuned per
    drug has ``drug_hyperparameters`` with each drug's tuned values; a drug without an entry could not
    be tuned and used ``best_hyperparameters``. ``execution`` records how the run was made (model
    ``config``, fold ``scopes`` with counts and checksums, the ``tuning`` settings, ``seed``, whether the model is
    ``transductive``) and is empty for a run that was not fitted, such as a prediction file.
    """

    identity: RunIdentity
    predictions: np.ndarray
    ground_truth: np.ndarray
    sample_ids: np.ndarray
    drug_ids: np.ndarray
    best_hyperparameters: dict[str, Any] = field(default_factory=dict)
    drug_hyperparameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    trials: list[TrialResult] | None = None
    raw_metrics: dict[str, float] = field(default_factory=dict)
    raw_per_drug_pearson: float | None = None

    @property
    def transductive(self) -> bool | None:
        """Whether the model saw the features of the predicted entities when fitted; ``None`` when not recorded.

        A run without an execution record (a prediction file) and one recorded before drevalpy recorded the fact
        are ``None``: unknown, not inductive.
        """
        value = self.execution.get("transductive")
        return None if value is None else bool(value)

    @property
    def n_scored(self) -> int:
        """Number of pairs that scoring uses: those whose prediction and ground truth are both finite."""
        return int(np.sum(np.isfinite(self.predictions) & np.isfinite(self.ground_truth)))

    @property
    def nbytes(self) -> int:
        """Approximate heap cost of the run's arrays, counting each shared ID string once."""
        total = self.predictions.nbytes + self.ground_truth.nbytes
        for ids in (self.sample_ids, self.drug_ids):
            total += ids.nbytes
            if ids.dtype == object:
                total += sum(sys.getsizeof(value) for value in set(ids.tolist()))
        if self.trials:
            total += sum(trial.predictions.nbytes for trial in self.trials)
        return total

    def per_group_score(self, group_by: GroupBy, metric: Metric | str) -> float:
        """Compute one metric's per-group score of the run: its mean over the groups where it is defined.

        :param group_by: One of :data:`~drevalpy.evaluation._grouping.GROUPINGS`.
        :param metric: The metric.
        :returns: The mean over the defined groups, ``NaN`` if there are none.
        """
        from drevalpy.evaluation import Metric, evaluate_per_group
        from drevalpy.evaluation._grouping import group_labeller

        metric = Metric(metric)
        scores = evaluate_per_group(self.predictions, self.ground_truth, metric, labels=group_labeller(group_by)(self))
        return scores.mean()[metric.value]

    def normalized_against(self, ref_run: RunResult) -> RunResult:
        """Normalize this run against the reference model's run on the same fold.

        :param ref_run: Ordinary run of the reference model on the same fold.
        :returns: A copy with reference-subtracted predictions and ground truth, recomputed metrics, and the
            unnormalized pooled metrics and per-drug Pearson kept in ``raw_metrics`` and ``raw_per_drug_pearson``.
            A pair the reference never predicted is normalized against 0.0, and of a pair the reference predicted
            twice the last prediction counts.
        """
        import pandas as pd

        from drevalpy.evaluation import Metric, evaluate

        ref_index = pd.MultiIndex.from_arrays(
            [np.asarray(ref_run.sample_ids, dtype=object), np.asarray(ref_run.drug_ids, dtype=object)]
        )
        ref_predictions = np.asarray(ref_run.predictions)
        if ref_index.has_duplicates:
            keep = ~ref_index.duplicated(keep="last")
            ref_index = ref_index[keep]
            ref_predictions = ref_predictions[keep]
        positions = ref_index.get_indexer(
            pd.MultiIndex.from_arrays(
                [np.asarray(self.sample_ids, dtype=object), np.asarray(self.drug_ids, dtype=object)]
            )
        )
        # get_indexer yields -1 for pairs the reference never predicted; those normalize against 0.0.
        ref_preds = np.where(positions >= 0, ref_predictions[positions.clip(min=0)], 0.0)

        norm_gt = self.ground_truth - ref_preds
        norm_pred = self.predictions - ref_preds
        return replace(
            self,
            predictions=norm_pred,
            ground_truth=norm_gt,
            metrics=evaluate(norm_pred, norm_gt),
            raw_metrics=dict(self.metrics),
            raw_per_drug_pearson=self.per_group_score("drug", Metric.PEARSON),
        )

    def without_arrays(self) -> RunResult:
        """Summarize a reference run without its arrays, as the leaderboard needs it.

        The reference model is normalized against itself, so its normalized predictions are all zero. The
        arrays are dropped because only the metrics are read, and a report must not keep them in memory.

        :returns: This run normalized against itself, with empty prediction and identifier arrays and no trials.
        """
        empty = np.empty(0)
        return replace(
            self.normalized_against(self),
            predictions=empty,
            ground_truth=empty,
            sample_ids=np.empty(0, dtype=object),
            drug_ids=np.empty(0, dtype=object),
            trials=None,
        )

    def __repr__(self) -> str:
        """Return a formatted summary."""

        def entries(items: Mapping[str, Any], format_value: Callable[[Any], str] = str) -> list[str]:
            return [f"        {key}: {format_value(value)}" for key, value in items.items()]

        identity = self.identity
        randomization = identity.randomization
        lines = [
            "RunResult",
            f"    Model: {identity.model_name}",
            f"    Dataset: {identity.dataset_name}",
            f"        Randomization: {randomization.label if randomization else None}",
            f"    Fold: {identity.fold_index}",
            f"        Measure: {identity.measure}",
            f"    Predictions: {len(self.predictions)} pairs",
            f"    Ground truth: {int(np.sum(~np.isnan(self.ground_truth)))} non-NaN values",
            f"    Scored: {self.n_scored} pairs",
        ]
        if self.best_hyperparameters:
            lines += ["    Hyperparameters:", *entries(self.best_hyperparameters)]
        if self.drug_hyperparameters:
            lines.append(f"    Drug hyperparameters: {len(self.drug_hyperparameters)} drugs")
        if self.metrics:
            lines += ["    Metrics:", *entries(self.metrics, "{:.4f}".format)]
        if self.trials:
            lines.append(f"    Trials: {len(self.trials)}")
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        """Save to a compressed .npz file.

        :param path: Output file path (should end in .npz); its parent directory is created if needed.
        """
        arrays: dict[str, np.ndarray] = {
            "predictions": self.predictions,
            "ground_truth": self.ground_truth,
            "sample_ids": np.asarray(self.sample_ids, dtype=str),
            "drug_ids": np.asarray(self.drug_ids, dtype=str),
        }
        trials_meta = None
        if self.trials:
            trials_meta = []
            for i, trial in enumerate(self.trials):
                arrays[f"trial_{i}_predictions"] = trial.predictions
                trials_meta.append({name: getattr(trial, name) for name in _TRIAL_META_FIELDS})
        meta = {name: getattr(self, name) for name in _META_FIELDS}
        meta["identity"] = self.identity.model_dump(mode="json")
        meta["trials"] = trials_meta
        arrays["_metadata"] = np.array(json.dumps(meta))
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path: str | Path, *, with_trials: bool = True) -> RunResult:
        """Load from a .npz file saved by ``save()``.

        :param path: Path to the .npz file.
        :param with_trials: Whether to read the ``trial_*_predictions`` arrays. These are
            typically an order of magnitude larger than the fold's own predictions and no
            visualization reads them, so the report path opts out. ``np.load`` is lazy, so
            skipping them means they are never read off disk.
        :returns: Reconstructed RunResult.
        """
        logger.debug("Loading run %s (with_trials=%s)", path, with_trials)
        with Path(path).open("rb") as handle, np.load(handle, allow_pickle=False) as data:
            meta = json.loads(str(data["_metadata"]))
            trials_meta = meta.pop("trials")
            identity = RunIdentity.model_validate(meta.pop("identity"))
            trials = None
            if with_trials and trials_meta:
                trials = [
                    TrialResult(**trial_meta, predictions=np.asarray(data[f"trial_{i}_predictions"]))
                    for i, trial_meta in enumerate(trials_meta)
                ]
            return cls(
                identity=identity,
                predictions=np.asarray(data["predictions"]),
                ground_truth=np.asarray(data["ground_truth"]),
                sample_ids=_intern_ids(data["sample_ids"]),
                drug_ids=_intern_ids(data["drug_ids"]),
                trials=trials,
                **meta,
            )


def metrics_table(runs: Sequence[RunResult]) -> pd.DataFrame:
    """Return the pooled metrics of *runs* as a table: one row per run and one column per metric.

    :param runs: The runs, in the order of the rows.
    :returns: Float scores indexed by ``model`` and ``fold_index``, the metrics in the order the runs name them;
        a metric a run does not report is NaN.
    """
    import pandas as pd

    index = pd.MultiIndex.from_arrays(
        [[run.identity.model_name for run in runs], [run.identity.fold_index for run in runs]],
        names=["model", "fold_index"],
    )
    return pd.DataFrame([run.metrics for run in runs], index=index, dtype=float)


_ARRAY_FIELDS = ("predictions", "ground_truth", "sample_ids", "drug_ids")
_META_FIELDS = tuple(f.name for f in fields(RunResult) if f.name not in (*_ARRAY_FIELDS, "identity", "trials"))
_TRIAL_META_FIELDS = tuple(f.name for f in fields(TrialResult) if f.name != "predictions")


def _intern_ids(ids: np.ndarray) -> np.ndarray:
    """Re-express a fixed-width unicode ID array as an object array of shared strings.

    IDs repeat heavily across a fold, and ``<U40`` costs 160 bytes per element whatever the ID length.

    :param ids: Array of entity ids, typically ``<U*`` as read from an npz.
    :returns: Object-dtype array of the same shape holding shared ``str`` objects.
    """
    unique, inverse = np.unique(ids, return_inverse=True)
    return unique.astype(object)[inverse]
