"""Violin plot of the metrics across folds (Plotly), drawn once for the PNG and the report.

One violin is the distribution of one metric over the folds of one model; :func:`_violins` collects them
once, so the figure and the report section cannot disagree.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from drevalpy.evaluation import Metric
from drevalpy.registry.visualization import register
from drevalpy.visualization.base import Plot
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from drevalpy.types.results import ExperimentResult

logger = logging.getLogger(__name__)


def _violins(result: ExperimentResult) -> dict[tuple[str, str], list[float]]:
    """Collect the distribution behind each violin: one per model and metric.

    Only non-randomized runs count, and only finite values: a model that never reports a
    metric gets no violin for it. Both outputs draw exactly these violins.

    :param result: Experiment to read.
    :returns: ``{(model, metric): value of each fold}``, metric-major in :class:`Metric` order.
    """
    violins: dict[tuple[str, str], list[float]] = {}
    for metric in Metric:
        for model in result.models:
            values = [
                run.metrics[metric.value]
                for run in model.select_runs()
                if math.isfinite(run.metrics.get(metric.value, math.nan))
            ]
            if values:
                violins[(model.model_name, metric.value)] = values
    return violins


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
        if not violins:
            logger.warning("violin: no metric has a finite value in any fold; the figure is empty")

        fig = go.Figure()
        for (model, metric), values in violins.items():
            label = f"{model}: {metric}"
            fig.add_trace(
                go.Violin(
                    y=values,
                    x=[label] * len(values),
                    name=label,
                    box_visible=True,
                    meanline_visible=True,
                )
            )

        fig.update_layout(title_text="All Metrics", height=600, width=1100)
        return fig
