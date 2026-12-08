"""Tests for the transductive mark: the shared label helper and the plots that carry it."""

from __future__ import annotations

import pytest

from drevalpy.types.results.experiment import ExperimentResult
from drevalpy.visualization.plots._utils import TRANSDUCTIVE_NOTE, model_labels, transductive_note
from drevalpy.visualization.plots.comparison_scatter import ComparisonScatterPlot
from drevalpy.visualization.plots.critical_difference import CriticalDifferencePlot
from drevalpy.visualization.plots.heatmap import HeatmapPlot
from drevalpy.visualization.plots.regression_scatter import RegressionScatterPlot
from drevalpy.visualization.plots.violin import ViolinPlot
from tests.synthetic import make_run_result


def _experiment(execution_of: dict[str, dict | None]) -> ExperimentResult:
    return ExperimentResult(
        [
            make_run_result(model_name=name, fold_index=fold, seed=index * 100 + fold, execution=execution)
            for index, (name, execution) in enumerate(execution_of.items())
            for fold in range(3)
        ]
    )


@pytest.fixture
def experiment() -> ExperimentResult:
    return _experiment({"A": {"transductive": True}, "B": {"transductive": False}, "C": None, "D": {}})


class TestHelpers:
    def test_only_a_model_recorded_as_transductive_gets_the_mark(self, experiment):
        assert model_labels(experiment.models) == {"A": "A†", "B": "B", "C": "C", "D": "D"}

    def test_the_note_appears_only_when_a_label_is_marked(self):
        assert transductive_note(["A†", "B"]) == TRANSDUCTIVE_NOTE
        assert transductive_note(["A", "B"]) is None

    def test_the_note_explains_the_mark(self):
        assert TRANSDUCTIVE_NOTE == "† transductive: sees the features of the predicted samples or drugs when fitted"


class TestPlotsCarryTheMark:
    def test_critical_difference_labels_and_notes(self, experiment):
        fig = CriticalDifferencePlot().figure(experiment)

        texts = [t.get_text() for t in fig.axes[0].texts]
        assert any("A†" in text for text in texts)
        assert not any("B†" in text or "C†" in text for text in texts)
        assert fig.get_supxlabel() == TRANSDUCTIVE_NOTE

    def test_heatmap_labels_and_notes(self, experiment):
        fig = HeatmapPlot().figure(experiment)

        assert "A†" in fig.data[0].y
        assert "B" in fig.data[0].y
        assert fig.layout.title.subtitle.text == TRANSDUCTIVE_NOTE

    def test_violin_labels_and_notes(self, experiment):
        fig = ViolinPlot().figure(experiment)

        assert any(trace.name.startswith("A†: ") for trace in fig.data)
        assert any(trace.name.startswith("B: ") for trace in fig.data)
        assert fig.layout.title.subtitle.text == TRANSDUCTIVE_NOTE

    def test_comparison_scatter_labels_and_notes(self, experiment):
        fig = ComparisonScatterPlot().figure(experiment)

        labels = [button.label for button in fig.layout.updatemenus[0].buttons]
        assert labels == ["A†", "B", "C", "D"]
        assert fig.layout.title.subtitle.text == TRANSDUCTIVE_NOTE

    def test_regression_scatter_labels_and_notes(self, experiment):
        marked = RegressionScatterPlot().figure(experiment.models[0])
        plain = RegressionScatterPlot().figure(experiment.models[1])

        assert marked.axes[0].get_title().startswith("A†: ")
        assert marked.get_supxlabel() == TRANSDUCTIVE_NOTE
        assert plain.axes[0].get_title().startswith("B: ")
        assert plain.get_supxlabel() == ""

    def test_no_plot_is_marked_without_a_transductive_model(self):
        experiment = _experiment({"A": None, "B": {"transductive": False}, "C": {}})

        assert HeatmapPlot().figure(experiment).layout.title.subtitle.text is None
        assert CriticalDifferencePlot().figure(experiment).get_supxlabel() == ""
