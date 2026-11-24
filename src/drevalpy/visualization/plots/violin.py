"""Violin plot of the metrics across folds (Plotly), drawn once for the PNG and the report."""

from __future__ import annotations

from typing import TYPE_CHECKING

from drevalpy.evaluation import Metric
from drevalpy.log import get_logger
from drevalpy.registry.visualization import register
from drevalpy.visualization.base import Plot
from drevalpy.visualization.plots._utils import runs_frame
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from drevalpy.types.results import ExperimentResult

logger = get_logger(__name__)


@register("violin", description="Violin plots of evaluation metrics across CV folds")
class ViolinPlot(Plot):
    """Violin plot showing metric distributions across folds per model."""

    requirements = frozenset({PlotRequirement.MULTIPLE_FOLDS})

    def figure(self, result: ExperimentResult) -> go.Figure:
        """Draw one violin per model and metric from the per-fold metrics.

        :param result: Experiment result with multiple folds.
        :returns: The Plotly figure.
        """
        import plotly.graph_objects as go

        df = runs_frame(result)
        df = df.dropna(axis=1, how="all")

        metrics = [m.value for m in Metric if m in df.columns]
        if not metrics:
            logger.warning("violin: no metric has a finite value in any fold; the figure is empty")

        fig = go.Figure()
        for metric in metrics:
            for _, tmp_df in df.groupby(["algorithm", "rand_setting", "test_mode"], sort=False):
                label = f"{tmp_df['algorithm'].iloc[0]}: {metric}"
                fig.add_trace(
                    go.Violin(
                        y=tmp_df[metric],
                        x=[label] * len(tmp_df[metric]),
                        name=label,
                        box_visible=True,
                        meanline_visible=True,
                    )
                )

        fig.update_layout(title_text="All Metrics", height=600, width=1100)
        return fig
