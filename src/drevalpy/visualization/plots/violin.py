"""Violin plot of the metrics across folds (Plotly), drawn once for the PNG and the report.

One violin is the distribution of one metric over the folds of one model; :func:`_violins` collects them
once, so the figure and the report section cannot disagree.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from drevalpy.evaluation import Metric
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


def _violins(result: ExperimentResult) -> pd.DataFrame:
    """Collect the distribution behind each violin: one per model and metric.

    Only non-randomized runs count, and only finite values: a model that never reports a
    metric gets no violin for it. Both outputs draw exactly these violins.

    :param result: Experiment to read.
    :returns: One row per fold with the columns ``model``, ``metric`` and ``value``, metric-major in
        :class:`Metric` order.
    """
    import numpy as np

    table = metrics_table(result.ordinary_runs)
    metrics = [metric.value for metric in Metric if metric.value in table.columns]
    values = table.reset_index().melt(id_vars="model", value_vars=metrics, var_name="metric")
    return values[np.isfinite(values["value"])]


@register("violin", description="Violin plots of evaluation metrics across CV folds")
class ViolinPlot(Plot):
    """Violin plot showing one metric distribution across folds per model."""

    requirements = frozenset({PlotRequirement.MULTIPLE_FOLDS})

    def figure(self, result: ExperimentResult) -> go.Figure:
        """Draw one violin per model and metric from the per-fold metrics.

        :param result: Experiment result with multiple folds.
        :returns: The Plotly figure.
        """
        import plotly.graph_objects as go

        violins = _violins(result)
        if violins.empty:
            logger.warning("violin: no metric has a finite value in any fold; the figure is empty")

        fig = go.Figure()
        models = violins["model"].map(model_labels(result.models))
        labels = models + ": " + violins["metric"]
        for label, values in violins["value"].groupby(labels, sort=False):
            fig.add_trace(
                go.Violin(
                    y=values.tolist(),
                    x=[label] * len(values),
                    name=label,
                    box_visible=True,
                    meanline_visible=True,
                )
            )

        fig.update_layout(title_text="All Metrics", height=600, width=1100)
        note_on_plotly(fig, models.unique())
        return fig
