"""Heatmap of the mean metrics and the pairwise SSMD of the models (Plotly), drawn once for the PNG and the report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.evaluation import Metric, MetricKind
from drevalpy.log import get_logger
from drevalpy.registry.visualization import register
from drevalpy.visualization.base import Plot
from drevalpy.visualization.plots._utils import runs_frame
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import pandas as pd
    import plotly.graph_objects as go
    from numpy.typing import ArrayLike

    from drevalpy.types.results import ExperimentResult

logger = get_logger(__name__)


def compute_ssmd(values_a: ArrayLike, values_b: ArrayLike) -> float:
    """Compute the Strictly Standardized Mean Difference between two arrays.

    SSMD = (mean_a - mean_b) / sqrt(var_a + var_b)

    :param values_a: Metric values for model A (across CV folds).
    :param values_b: Metric values for model B (across CV folds).
    :returns: SSMD value, or NaN if either array has fewer than two values or the denominator is zero.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    mu_a, mu_b = a.mean(), b.mean()
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    denom = var_a + var_b
    if denom <= 0:
        return float("nan")
    return float((mu_a - mu_b) / np.sqrt(denom))


def _ssmd_matrix(df: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """Build the pairwise SSMD matrix of the models on *metric*.

    :param df: Per-run frame from :func:`~drevalpy.visualization.plots._utils.runs_frame`.
    :param metric: Metric to compare the models on.
    :returns: Models by models SSMD matrix, or an empty frame if *metric* is not a column.
    """
    import pandas as pd

    if metric.value not in df.columns:
        return pd.DataFrame()

    values = {model: group.astype(float).dropna() for model, group in df.groupby("algorithm", sort=False)[metric.value]}
    matrix = pd.DataFrame(index=list(values), columns=list(values), dtype=float)
    for m1, values_m1 in values.items():
        for m2, values_m2 in values.items():
            matrix.loc[m1, m2] = 0.0 if m1 == m2 else compute_ssmd(values_m1, values_m2)
    return matrix.astype(float)


@dataclass(frozen=True)
class _MeanPanel:
    """A panel of the mean and standard error of the metrics of one kind, per model and setting."""

    title: str
    kind: MetricKind
    colorscale: str

    def trace(self, df: pd.DataFrame) -> go.Heatmap | None:
        """Draw the means of the metrics of :attr:`kind`, best model last (first for an error).

        :param df: Per-run frame from :func:`~drevalpy.visualization.plots._utils.runs_frame`.
        :returns: The heatmap, or ``None`` when no run reports a metric of this kind.
        """
        import plotly.graph_objects as go

        columns = [metric.value for metric in Metric if metric.kind is self.kind and metric in df.columns]
        if not columns:
            return None
        ascending = self.kind is not MetricKind.ERROR
        grouped = df.astype(dict.fromkeys(columns, float)).groupby(["algorithm", "rand_setting", "test_mode"])[columns]
        dt = grouped.mean().sort_values(by=columns[0], ascending=ascending)
        dt_std = grouped.sem().fillna(0.0).loc[dt.index]
        text_labels = dt.round(3).astype(str) + " ± " + dt_std.round(3).astype(str)
        return go.Heatmap(
            z=dt.values,
            x=list(dt.columns),
            y=list(dt.index.get_level_values("algorithm")),
            colorscale=self.colorscale,
            texttemplate="%{text}",
            text=text_labels.values,
            textfont={"size": 12},
            showscale=False,
        )


@dataclass(frozen=True)
class _SsmdPanel:
    """A panel of the pairwise SSMD of the models on one metric."""

    title: str
    metric: Metric

    def trace(self, df: pd.DataFrame) -> go.Heatmap | None:
        """Draw the SSMD matrix of :attr:`metric`, the models sorted by their largest SSMD.

        :param df: Per-run frame from :func:`~drevalpy.visualization.plots._utils.runs_frame`.
        :returns: The heatmap, or ``None`` when no run reports the metric.
        """
        import plotly.graph_objects as go

        dt = _ssmd_matrix(df, self.metric)
        if dt.empty:
            return None
        dt["sort_key"] = dt.max(axis=1)
        dt = dt.sort_values(by="sort_key", ascending=True).drop(columns=["sort_key"])
        dt = dt[dt.index]
        return go.Heatmap(
            z=dt.values,
            x=list(dt.columns),
            y=list(dt.index),
            colorscale="RdBu",
            texttemplate="%{text}",
            text=dt.round(3).astype(str).values,
            textfont={"size": 12},
            showscale=False,
        )


#: The panels from top to bottom: the means of each kind of metric, then the SSMD of ``R^2`` and ``MSE``.
_PANELS = (
    _MeanPanel("Mean R^2", MetricKind.FIT, "Blues"),
    _MeanPanel("Mean Correlations", MetricKind.CORRELATION, "Viridis"),
    _MeanPanel("Mean Errors", MetricKind.ERROR, "hot"),
    _SsmdPanel("SSMD for R^2", Metric.R2),
    _SsmdPanel("SSMD for MSE", Metric.MSE),
)


@register("heatmap", description="Heatmap of mean metrics per model")
class HeatmapPlot(Plot):
    """Heatmap showing mean metric values (rows=models, cols=metrics) with SSMD subplots."""

    requirements = frozenset({PlotRequirement.MULTIPLE_FOLDS})

    def figure(self, result: ExperimentResult) -> go.Figure:
        """Draw the Plotly heatmap figure with mean metrics and SSMD panels.

        :param result: Experiment result with multiple folds.
        :returns: The Plotly figure.
        """
        from plotly.subplots import make_subplots

        df = runs_frame(result)
        if not any(metric in df.columns for metric in Metric):
            logger.warning("heatmap: none of the expected metrics are present; the panels will be empty")

        fig = make_subplots(
            rows=len(_PANELS),
            cols=1,
            subplot_titles=tuple(panel.title for panel in _PANELS),
            vertical_spacing=0.1,
        )
        for row, panel in enumerate(_PANELS, start=1):
            trace = panel.trace(df)
            if trace is not None:
                fig.add_trace(trace, row=row, col=1)

        n_models = len(result.models)
        height_per_model = 35
        new_height = min(500 + n_models * height_per_model, 5000)
        fig.update_layout(
            height=new_height,
            width=1300,
            title_text="Heatmap of the evaluation metrics",
        )
        return fig
