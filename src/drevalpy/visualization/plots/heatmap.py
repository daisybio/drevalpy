"""Heatmap of the mean metrics and the pairwise SSMD of the models (Plotly), drawn once for the PNG and the report."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.evaluation import Metric, MetricKind
from drevalpy.registry.visualization import register
from drevalpy.types.results.run import metrics_table
from drevalpy.visualization.base import Plot
from drevalpy.visualization.plots._utils import model_labels, note_on_plotly
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import pandas as pd
    import plotly.graph_objects as go

    from drevalpy.types.results import ExperimentResult

logger = logging.getLogger(__name__)


def _ssmd_matrix(df: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """Build the pairwise Strictly Standardized Mean Difference of the models on *metric*.

    The SSMD of models A and B is ``(mean_a - mean_b) / sqrt(var_a + var_b)`` over their folds (sample
    variance). It is NaN for a pair where either model has fewer than two folds or both variances are zero,
    and 0 on the diagonal.

    :param df: Metrics of the ordinary runs, from :func:`~drevalpy.types.results.run.metrics_table`.
    :param metric: Metric to compare the models on.
    :returns: Models by models SSMD matrix, or an empty frame if *metric* is not a column.
    """
    import pandas as pd

    if metric.value not in df.columns:
        return pd.DataFrame()

    grouped = df[metric.value].groupby(level="model", sort=False)
    mean, var = grouped.mean().to_numpy(), grouped.var(ddof=1).to_numpy()
    variance = var[:, None] + var[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ssmd = np.where(variance > 0, (mean[:, None] - mean[None, :]) / np.sqrt(variance), np.nan)
    np.fill_diagonal(ssmd, 0.0)
    models = list(grouped.groups)
    return pd.DataFrame(ssmd, index=models, columns=models)


@dataclass(frozen=True)
class _MeanPanel:
    """A panel of the mean and standard error of the metrics of one kind, per model and setting."""

    title: str
    kind: MetricKind
    colorscale: str

    def trace(self, df: pd.DataFrame) -> go.Heatmap | None:
        """Draw the means of the metrics of :attr:`kind`, best model last (first for an error).

        :param df: Metrics of the ordinary runs, from :func:`~drevalpy.types.results.run.metrics_table`.
        :returns: The heatmap, or ``None`` when no run reports a metric of this kind.
        """
        import plotly.graph_objects as go

        columns = [metric.value for metric in Metric if metric.kind is self.kind and metric in df.columns]
        if not columns:
            return None
        ascending = self.kind is not MetricKind.ERROR
        grouped = df[columns].groupby(level="model")
        dt = grouped.mean().sort_values(by=columns[0], ascending=ascending)
        dt_std = grouped.sem().fillna(0.0).loc[dt.index]
        text_labels = dt.round(3).astype(str) + " ± " + dt_std.round(3).astype(str)
        return go.Heatmap(
            z=dt.values,
            x=list(dt.columns),
            y=list(dt.index),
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

        :param df: Metrics of the ordinary runs, from :func:`~drevalpy.types.results.run.metrics_table`.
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

        df = metrics_table(result.ordinary_runs)
        labels = model_labels(result.models)
        df = df.rename(index=labels, level="model")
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
        note_on_plotly(fig, labels.values())
        return fig
