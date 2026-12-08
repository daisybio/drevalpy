"""The leaderboard table: one row per model with the four ranked metrics.

The columns follow the DrEvalPy 1.7.0 ``create_leaderboard.load_results`` table:

* ``PCC``: the Pearson correlation of the predictions, normalized when the experiment was normalized
  against a reference model;
* ``RMSE``: the root mean square error of the unnormalized predictions;
* ``Pearson``: the raw (unnormalized) pooled Pearson correlation;
* ``Pearson_per_drug``: the per-group Pearson correlation within each drug, averaged over the drugs where it
  is defined (see :mod:`drevalpy.evaluation._scoring`) and then over folds.

Each has a ``_std`` column with the sample standard deviation (``ddof=1``) over folds, ``0`` for a
single fold. After :meth:`~drevalpy.types.results.ExperimentResult.normalize` the unnormalized
numbers come from ``RunResult.raw_metrics`` and ``RunResult.raw_per_drug_pearson``, because the
runs themselves then hold residuals. The ``is_transductive`` column and :class:`TransductiveMode` let the plot
mark, separate or drop the models that see the features of the predicted entities when fitted. ``pandas`` is
imported inside the function, like ``matplotlib`` in the drawing helpers.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from drevalpy.evaluation import Metric

if TYPE_CHECKING:
    import pandas as pd

    from drevalpy.types.results import ExperimentResult
    from drevalpy.types.results.run import RunResult

#: Metric columns of the table, each followed by its ``_std`` column.
METRIC_COLUMNS = ("PCC", "RMSE", "Pearson", "Pearson_per_drug")

_NAN = float("nan")


class TransductiveMode(StrEnum):
    """How the leaderboard treats transductive models, which see the features of the predicted entities when fitted."""

    #: Rank them with the others, hatched in the bars, and leave them out of the medals.
    MARK = "mark"
    #: Rank inductive and transductive models in separate blocks of panels.
    SEPARATE = "separate"
    #: Drop them from the leaderboard.
    EXCLUDE = "exclude"


def _run_row(run: RunResult, normalized: bool) -> dict:
    """Read the four leaderboard metrics of one run.

    :param run: Ordinary run of a model, or the summary of the reference model.
    :param normalized: Whether the experiment was normalized against a reference model.
    :returns: The model name and one value per entry of :data:`METRIC_COLUMNS`, NaN where unavailable.
    """
    if run.raw_metrics:
        raw, per_drug = run.raw_metrics, run.raw_per_drug_pearson
    elif normalized:
        raw, per_drug = {}, None
    else:
        raw, per_drug = run.metrics, run.per_group_score("drug", Metric.PEARSON)
    return {
        "model": run.identity.model_name,
        "PCC": run.metrics.get("Pearson", _NAN),
        "RMSE": raw.get("RMSE", run.metrics.get("RMSE", _NAN)),
        "Pearson": raw.get("Pearson", _NAN),
        "Pearson_per_drug": _NAN if per_drug is None else per_drug,
    }


def build_leaderboard_df(result: ExperimentResult) -> pd.DataFrame:
    """Build the aggregated leaderboard table from an ExperimentResult.

    :param result: Experiment to rank. The reference model of a normalized experiment is included
        as a baseline row, as in DrEvalPy 1.7.0.
    :returns: One row per model with the mean and standard deviation of every metric over folds, the
        ``is_baseline`` flag (names starting with ``Naive``) and the ``is_transductive`` flag (the model records
        that it is transductive; an unknown value counts as inductive), sorted by ``PCC`` descending.
    """
    import pandas as pd

    normalized = result.normalized_by is not None
    columns = ["model"]
    for name in METRIC_COLUMNS:
        columns += [name, f"{name}_std"]
    df = pd.DataFrame([_run_row(run, normalized) for run in result.ranked_runs], columns=["model", *METRIC_COLUMNS])
    if df.empty:
        return pd.DataFrame(columns=[*columns, "is_baseline", "is_transductive"])

    df_agg = df.groupby("model").agg(dict.fromkeys(METRIC_COLUMNS, ["mean", "std"])).reset_index()
    df_agg.columns = columns
    for name in METRIC_COLUMNS:
        df_agg[f"{name}_std"] = df_agg[f"{name}_std"].fillna(0)
    df_agg["is_baseline"] = df_agg["model"].str.startswith("Naive")
    df_agg["is_transductive"] = df_agg["model"].isin(
        [model.model_name for model in result.models if model.transductive]
    )
    return df_agg.sort_values("PCC", ascending=False).reset_index(drop=True)


def leaderboard_blocks(df: pd.DataFrame, mode: TransductiveMode) -> list[tuple[str, pd.DataFrame]]:
    """Split the leaderboard table into the blocks that are ranked separately.

    :param df: The table from :func:`build_leaderboard_df`.
    :param mode: How transductive models are treated.
    :returns: ``("", df)`` for ``MARK``; ``("", inductive models)`` for ``EXCLUDE``; for ``SEPARATE`` the
        ``"Inductive"`` and ``"Transductive"`` models, each left out when it has no model.
    """
    inductive, transductive = df[~df["is_transductive"]], df[df["is_transductive"]]
    if mode is TransductiveMode.MARK:
        return [("", df)]
    if mode is TransductiveMode.EXCLUDE:
        return [("", inductive)]
    return [(name, block) for name, block in (("Inductive", inductive), ("Transductive", transductive)) if len(block)]
