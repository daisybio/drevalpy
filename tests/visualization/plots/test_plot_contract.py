"""Every built-in plot keeps no state: drawing a result leaves the instance as it was."""

from __future__ import annotations

import pytest

from drevalpy.types.results import ModelResult
from drevalpy.visualization.base import Section
from drevalpy.visualization.plots.comparison_scatter import ComparisonScatterPlot
from drevalpy.visualization.plots.critical_difference import CriticalDifferencePlot
from drevalpy.visualization.plots.heatmap import HeatmapPlot
from drevalpy.visualization.plots.leaderboard import LeaderboardPlot
from drevalpy.visualization.plots.regression_scatter import RegressionScatterPlot
from drevalpy.visualization.plots.violin import ViolinPlot

BUILTIN_PLOTS = {
    "comparison_scatter": ComparisonScatterPlot,
    "critical_difference": CriticalDifferencePlot,
    "heatmap": HeatmapPlot,
    "leaderboard": LeaderboardPlot,
    "regression_scatter": RegressionScatterPlot,
    "violin": ViolinPlot,
}


class TestStateless:
    pytestmark = pytest.mark.slow

    @pytest.mark.parametrize("plot_class", BUILTIN_PLOTS.values(), ids=BUILTIN_PLOTS)
    def test_drawing_leaves_the_instance_unchanged(self, plot_class, experiment) -> None:
        plot = plot_class()
        before = dict(vars(plot))
        result = experiment.models[0] if plot_class.result_type is ModelResult else experiment

        sections = plot.sections(result)
        plot.figure(result)

        assert vars(plot) == before
        assert sections
        assert all(isinstance(section, Section) for section in sections)
