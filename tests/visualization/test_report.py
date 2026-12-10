"""Tests for :mod:`drevalpy.visualization.report`."""

from __future__ import annotations

import dataclasses
import gc
import logging
import re
import weakref
from collections.abc import Iterator
from typing import Any, ClassVar, NamedTuple

import multiqc
import pytest
from matplotlib.figure import Figure
from upath import UPath

from drevalpy.registry import visualization
from drevalpy.types.results.experiment import ExperimentResult
from drevalpy.types.results.model import ModelResult
from drevalpy.visualization.base import Plot, Section
from drevalpy.visualization.report import (
    Report,
    ReportModule,
    _applicable_plots,
    _transductive_module,
    report,
    save_all_png,
)
from tests.synthetic import (
    REFERENCE_MODEL,
    make_experiment_result,
    make_model_result,
    make_run_failure,
    make_run_result,
)


class _StubPlot(Plot):
    """Records every result it is asked to draw and emits one trivial section."""

    name = "stub_viz"
    stub_sections: ClassVar[list[Section]] = [Section(name="Stub", anchor="stub_section", content="<p>stub</p>")]
    drawn: ClassVar[list[Any]] = []

    def figure(self, result) -> Figure:
        type(self).drawn.append(result)
        return Figure(figsize=(1, 1))

    def sections(self, result) -> list[Section]:
        type(self).drawn.append(result)
        return list(self.stub_sections)


@pytest.fixture(scope="module", autouse=True)
def _isolate_multiqc_config() -> Iterator[None]:
    """Reset MultiQC's global config once per module; per-test resets clear only report state."""
    multiqc.reset()
    yield
    multiqc.reset()


@pytest.fixture(autouse=True)
def _reset_multiqc() -> Iterator[None]:
    """Isolate MultiQC report state between tests."""
    multiqc.report.reset()
    yield
    multiqc.report.reset()


@pytest.fixture
def only_stub_is_applicable(monkeypatch) -> type[_StubPlot]:
    """Restrict the report to a single cheap, experiment-level plot."""
    _make_applicable(monkeypatch, _StubPlot, ExperimentResult)
    return _StubPlot


def _make_applicable(monkeypatch, plot_cls: type[Plot], result_type: type) -> None:
    """Make *plot_cls* the only applicable plot, consuming *result_type*, with an empty record."""
    monkeypatch.setattr(visualization, "applicable", lambda experiment: [plot_cls])
    monkeypatch.setattr(plot_cls, "result_type", result_type)
    monkeypatch.setattr(_StubPlot, "drawn", [])


class _BuiltReport(NamedTuple):
    """A shared build: ``modules`` is snapshotted while the build was current."""

    out: UPath
    modules: list[Any]
    records: list[logging.LogRecord]


def _build_report(out: UPath, result, **kwargs) -> _BuiltReport:
    """Build and save a report once, capturing its modules and the module logger's records."""
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("drevalpy.visualization.report")
    logger.addHandler(handler)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        built = report(result, **kwargs)
        built.save(out)
        modules = list(built.modules)
    finally:
        logger.setLevel(previous_level)
        logger.removeHandler(handler)
    return _BuiltReport(out, modules, records)


@pytest.fixture(scope="module")
def experiment() -> ExperimentResult:
    """The default synthetic experiment with every model recorded as inductive, so the report adds no extra module."""
    runs = [run for model in make_experiment_result().models for run in model.runs]
    return ExperimentResult([dataclasses.replace(run, execution={"transductive": False}) for run in runs])


@pytest.fixture(scope="module")
def normalized_real_report(tmp_path_factory) -> _BuiltReport:
    """A normalized report from the real plots (regression: an all-NaN PCC column broke the leaderboard)."""
    return _build_report(
        tmp_path_factory.mktemp("normalized_report"),
        make_experiment_result(n_models=4, n_folds=3),
        title="Normalized",
        reference_model=REFERENCE_MODEL,
    )


@pytest.fixture(scope="module")
def logged_stub_report(experiment: ExperimentResult, tmp_path_factory) -> _BuiltReport:
    """One stub-plot build, shared by the tests that only read its log."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _make_applicable(monkeypatch, _StubPlot, ExperimentResult)
        return _build_report(tmp_path_factory.mktemp("logged"), experiment)


class TestReportSave:
    pytestmark = pytest.mark.slow

    def test_adds_one_multiqc_module_per_module_and_empty_content_becomes_a_string(self, tmp_path):
        sections = (Section(name="S", anchor="s", content="x"), Section(name="T", anchor="t"))

        Report("Saved", (ReportModule("My module", "my", sections),)).save(tmp_path)

        assert [m.name for m in multiqc.report.modules] == ["My module"]
        assert [s.name for s in multiqc.report.modules[0].sections] == ["S", "T"]
        assert multiqc.report.modules[0].sections[1].content == ""

    def test_replaces_the_modules_of_an_earlier_save(self, tmp_path):
        first = ReportModule("First", "first", (Section(name="S", anchor="s", content="x"),))
        second = ReportModule("Second", "second", (Section(name="S", anchor="s", content="x"),))

        Report("One", (first,)).save(tmp_path / "one")
        Report("Two", (second,)).save(tmp_path / "two")

        assert [m.name for m in multiqc.report.modules] == ["Second"]


class TestApplicablePlots:
    def test_experiment_plots_get_the_experiment_and_model_plots_get_each_model(self, experiment, monkeypatch):
        _make_applicable(monkeypatch, _StubPlot, ExperimentResult)
        assert list(_applicable_plots(experiment)) == [(_StubPlot, [experiment])]

        _make_applicable(monkeypatch, _StubPlot, ModelResult)
        ((plot_cls, models),) = list(_applicable_plots(experiment))
        assert plot_cls is _StubPlot
        assert [model.model_name for model in models] == experiment.model_names

        monkeypatch.setattr(visualization, "applicable", lambda experiment: [])
        assert list(_applicable_plots(experiment)) == []

    @pytest.mark.parametrize(
        ("n_models", "n_folds", "expected"),
        [
            pytest.param(1, 1, {"regression_scatter"}, id="one-model-one-fold"),
            pytest.param(1, 3, {"regression_scatter", "heatmap", "violin"}, id="one-model-three-folds"),
            pytest.param(2, 1, {"regression_scatter", "comparison_scatter", "leaderboard"}, id="two-models-one-fold"),
            pytest.param(
                2,
                3,
                {"regression_scatter", "comparison_scatter", "leaderboard", "heatmap", "violin"},
                id="two-models-three-folds",
            ),
            pytest.param(
                3,
                3,
                {
                    "regression_scatter",
                    "comparison_scatter",
                    "leaderboard",
                    "heatmap",
                    "violin",
                    "critical_difference",
                },
                id="three-models-three-folds",
            ),
        ],
    )
    def test_a_plot_is_built_exactly_when_its_requirements_are_met(self, n_models, n_folds, expected):
        experiment = make_experiment_result(n_models=n_models, n_folds=n_folds)

        assert {cls.name for cls, _ in _applicable_plots(experiment)} == expected

    def test_a_normalized_experiment_counts_its_reference_model_for_the_plots_that_list_it(self):
        one_model_and_reference = make_experiment_result(n_models=2, n_folds=3).normalize(REFERENCE_MODEL)
        two_models_and_reference = make_experiment_result(n_models=3, n_folds=3).normalize(REFERENCE_MODEL)

        names = {cls.name for cls, _ in _applicable_plots(one_model_and_reference)}
        assert "leaderboard" in names
        assert "comparison_scatter" not in names
        assert "critical_difference" not in names
        assert "critical_difference" in {cls.name for cls, _ in _applicable_plots(two_models_and_reference)}


class TestBuildReport:
    pytestmark = pytest.mark.slow

    def test_returns_the_title_and_one_module_per_applicable_plot_without_touching_multiqc(
        self, experiment, only_stub_is_applicable
    ):
        built = report(experiment, title="W4 Report")

        assert built.title == "W4 Report"
        assert [(m.name, m.anchor) for m in built.modules] == [("stub_viz", "stub_viz")]
        assert multiqc.report.modules == []

    def test_writes_a_multiqc_html_report_for_every_applicable_plot(self, experiment, tmp_path):
        report(experiment, title="W4 Report").save(tmp_path / "report")

        assert [p.name for p in (tmp_path / "report").glob("*.html")] == ["W4-Report_multiqc_report.html"]

    def test_save_creates_directories_and_accepts_a_string_path(self, experiment, tmp_path, only_stub_is_applicable):
        out = tmp_path / "deep" / "nested"

        report(experiment).save(str(out))

        assert any(out.glob("*.html"))

    @pytest.mark.parametrize(
        ("result", "n_folds"),
        [(make_run_result(model_name="ElasticNet"), 1), (make_model_result(model_name="ElasticNet", n_folds=3), 3)],
        ids=["run", "model"],
    )
    def test_wraps_a_bare_run_or_model_result(self, only_stub_is_applicable, result, n_folds):
        report(result)

        (experiment,) = only_stub_is_applicable.drawn
        assert experiment.model_names == ["ElasticNet"]
        assert experiment.max_folds == n_folds

    def test_normalizes_against_the_reference_model_when_asked(self, experiment, only_stub_is_applicable):
        report(experiment, reference_model=REFERENCE_MODEL)

        normalized = only_stub_is_applicable.drawn[0]
        assert normalized.normalized_by == REFERENCE_MODEL
        assert REFERENCE_MODEL not in normalized.model_names

    def test_releases_the_unnormalized_experiment(self, only_stub_is_applicable):
        sentinel: list[weakref.ref] = []

        def built_inline() -> ExperimentResult:
            experiment = make_experiment_result(n_models=2, n_folds=1)
            sentinel.append(weakref.ref(experiment))
            return experiment

        report(built_inline(), reference_model=REFERENCE_MODEL)
        gc.collect()

        assert sentinel[0]() is None

    def test_every_real_plot_survives_normalization_and_the_leaderboard_has_values(
        self, normalized_real_report: _BuiltReport
    ) -> None:
        assert [p.name for p in normalized_real_report.out.glob("*.html")] == ["Normalized_multiqc_report.html"]
        leaderboard = next(m for m in normalized_real_report.modules if m.name == "leaderboard")
        assert "No data available" not in leaderboard.sections[0].content
        assert "data:image/png;base64," in leaderboard.sections[0].content


class TestLogging:
    pytestmark = pytest.mark.slow

    def test_logs_counts_before_writing_and_confirms_the_write(self, logged_stub_report: _BuiltReport) -> None:
        messages = [r.getMessage() for r in logged_stub_report.records]
        assert any("3 models (3 model pairs)" in m for m in messages)
        assert any("report: writing 1 modules / 1 sections" in m for m in messages)
        assert messages[-1].startswith("report: written | rss=")

    def test_logs_the_reference_model_before_normalizing(self, experiment, only_stub_is_applicable, caplog):
        with caplog.at_level(logging.INFO, logger="drevalpy.visualization.report"):
            report(experiment, reference_model=REFERENCE_MODEL)

        assert any(f"Normalizing against reference model '{REFERENCE_MODEL}'" in r.getMessage() for r in caplog.records)

    def test_experiment_plot_logs_one_summary_at_info_and_computing_at_debug(
        self, experiment, only_stub_is_applicable, caplog
    ):
        with caplog.at_level(logging.DEBUG, logger="drevalpy.visualization.report"):
            report(experiment)

        info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert sum(m.startswith("plot stub_viz: done in") for m in info) == 1
        assert not any("computing" in m for m in info)
        assert any(m.startswith("plot stub_viz: computing | rss=") for m in debug)

    def test_model_plot_logs_one_summary_at_info_and_per_model_timing_at_debug(self, experiment, monkeypatch, caplog):
        _make_applicable(monkeypatch, _StubPlot, ModelResult)
        with caplog.at_level(logging.DEBUG, logger="drevalpy.visualization.report"):
            report(experiment)

        info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert sum(m.startswith(f"plot stub_viz: {experiment.n_models} models done in") for m in info) == 1
        assert not any(m.startswith("plot stub_viz (") for m in info)
        for name in experiment.model_names:
            assert any(m.startswith(f"plot stub_viz ({name}): computing | rss=") for m in debug)
            assert any(m.startswith(f"plot stub_viz ({name}): done in") and re.search(r"rss [+-]\d", m) for m in debug)


class TestFailedRuns:
    pytestmark = pytest.mark.slow

    def test_a_failed_runs_module_lists_every_failure_with_escaped_messages(
        self, experiment, tmp_path, only_stub_is_applicable
    ):
        failures = (
            make_run_failure("ElasticNet", 1, ("SVRC", "gene_expression"), None, "ValueError", "bad <b>input</b>"),
            make_run_failure("Ridge", 0, None, 2, "RuntimeError", "boom"),
        )

        built = _build_report(tmp_path / "failed", ExperimentResult(list(experiment.models[0].runs), failures))

        content = next(m for m in built.modules if m.name == "Failed runs").sections[0].content
        assert content.count("<tr") == 3
        assert "SVRC (gene_expression)" in content
        assert "RuntimeError" in content
        assert "bad &lt;b&gt;input&lt;/b&gt;" in content
        assert "<b>input</b>" not in content

    def test_no_module_without_failures(self, experiment, tmp_path, only_stub_is_applicable):
        built = _build_report(tmp_path / "clean", experiment)

        assert [m.name for m in built.modules] == ["stub_viz"]


class TestSaveAllPng:
    def test_writes_one_png_per_experiment_level_plot_creating_directories(
        self, experiment, tmp_path, only_stub_is_applicable
    ):
        out = tmp_path / "deep" / "pngs"

        save_all_png(experiment, out)

        assert [p.name for p in out.iterdir()] == ["stub_viz.png"]

    def test_writes_one_png_per_model_for_model_level_plots(self, experiment, tmp_path, monkeypatch):
        _make_applicable(monkeypatch, _StubPlot, ModelResult)

        save_all_png(experiment, tmp_path)

        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            f"stub_viz_{name}.png" for name in experiment.model_names
        )

    def test_normalizes_against_the_reference_model_when_asked(self, experiment, tmp_path, only_stub_is_applicable):
        save_all_png(experiment, tmp_path / "norm_pngs", reference_model=REFERENCE_MODEL)

        assert only_stub_is_applicable.drawn[0].normalized_by == REFERENCE_MODEL

    def test_plotly_plots_are_skipped_with_one_warning_where_png_export_is_unsupported(
        self, experiment, tmp_path, monkeypatch, caplog
    ):
        class _PlotlyStub(_StubPlot):
            name = "plotly_stub"

            def figure(self, result) -> object:
                return object()

        _make_applicable(monkeypatch, _PlotlyStub, ExperimentResult)
        monkeypatch.setattr("drevalpy.visualization.report.plotly_png_supported", lambda: False)

        with caplog.at_level(logging.WARNING, logger="drevalpy.visualization.report"):
            save_all_png(experiment, tmp_path)

        assert list(tmp_path.iterdir()) == []
        assert "Skipped the Plotly plots plotly_stub" in caplog.text


class TestTransductiveModule:
    def test_lists_the_transductive_models_with_the_split_mode_and_the_unknown_ones(self):
        experiment = ExperimentResult(
            [
                make_run_result(model_name=name, fold_index=fold, execution=execution)
                for name, execution in (("A", {"transductive": True}), ("B", {"transductive": False}), ("C", None))
                for fold in range(2)
            ]
        )

        module = _transductive_module(experiment)

        assert module is not None
        content = module.sections[0].content
        assert content is not None
        assert f"Transductive models in the {experiment.split_mode} split: A." in content
        assert "B" not in content.split("Not recorded")[0].split("split:")[1]
        assert "Not recorded whether these models are transductive: C." in content

    def test_is_absent_when_every_model_is_inductive(self):
        experiment = ExperimentResult([make_run_result(execution={"transductive": False})])

        assert _transductive_module(experiment) is None

    def test_a_model_of_unknown_kind_alone_is_listed_as_unknown(self):
        module = _transductive_module(ExperimentResult([make_run_result(model_name="C", execution={})]))

        assert module is not None
        content = module.sections[0].content
        assert content is not None
        assert "Transductive models in" not in content
        assert "C." in content

    def test_the_report_leads_with_the_module(self):
        experiment = ExperimentResult([make_run_result(execution={"transductive": True})])

        assert report(experiment).modules[0].anchor == "transductive_models"
