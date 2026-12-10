"""Tests for the leaderboard plot: its table, its drawing helpers and the ``LeaderboardPlot`` itself."""

from __future__ import annotations

import dataclasses
import logging

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from drevalpy.evaluation import evaluate
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results.experiment import ExperimentResult
from drevalpy.types.results.run import RunResult
from drevalpy.visualization.plots._leaderboard_draw import (
    DARK_THEME,
    axis_bounds,
    get_test_mode_name,
    gradient_char_colors,
)
from drevalpy.visualization.plots._leaderboard_table import build_leaderboard_df
from drevalpy.visualization.plots.leaderboard import LeaderboardPlot
from tests.synthetic import REFERENCE_MODEL, make_experiment_result, make_run_result


@pytest.fixture(autouse=True)
def _isolate_matplotlib_state():
    with plt.rc_context():
        yield
    plt.close("all")


@pytest.fixture
def figure(experiment) -> Figure:
    return LeaderboardPlot().figure(experiment)


def _visible_axes(fig) -> list:
    return [ax for ax in fig.axes if ax.axison]


class TestFourPanels:
    @pytest.fixture
    def figure(self, experiment) -> Figure:
        return LeaderboardPlot().figure(experiment.normalize(REFERENCE_MODEL))

    def test_a_normalized_experiment_draws_four_titled_panels_on_two_rows(self, figure):
        axes = _visible_axes(figure)

        assert [ax.get_xlabel() for ax in axes] == [
            "Normalized PCC",
            "Root Mean Square Error",
            "Raw PCC",
            "Per-drug Pearson",
        ]
        assert axes[2].get_title() == "Raw PCC  \u2191  higher is better"
        assert axes[3].get_title() == "Per-drug Pearson  \u2191  higher is better"
        assert "Normalized Pearson" in axes[0].get_title()
        assert figure.get_size_inches()[1] == pytest.approx(24.0)

    def test_the_reference_model_is_ranked_and_raw_pearson_ranks_by_raw_pearson(self, figure, experiment):
        raw = {m.model_name: np.mean([r.metrics["Pearson"] for r in m.runs]) for m in experiment.models}

        assert REFERENCE_MODEL in {label.get_text() for label in figure.axes[0].get_yticklabels()}
        labels = [label.get_text() for label in figure.axes[2].get_yticklabels()]
        assert labels == sorted(raw, key=raw.__getitem__, reverse=True)

    def test_two_panels_use_a_single_row(self):
        result = ExperimentResult(
            [
                make_run_result(
                    model_name=name, fold_index=i, n_pairs=1, n_drugs=1, metrics={"Pearson": 0.5, "RMSE": 1.0}
                )
                for name in ("A", "B")
                for i in range(2)
            ]
        )
        fig = LeaderboardPlot().figure(result)

        assert len(fig.axes) == 2
        assert fig.get_size_inches()[1] == pytest.approx(12.0)


class TestFigure:
    def test_a_plain_experiment_draws_three_directional_panels_with_every_model_labelled(self, figure, experiment):
        axes = _visible_axes(figure)

        assert [ax.get_xlabel() for ax in axes] == ["PCC", "Root Mean Square Error", "Per-drug Pearson"]
        assert "higher is better" in axes[0].get_title()
        assert "lower is better" in axes[1].get_title()
        assert {label.get_text() for label in axes[0].get_yticklabels()} == set(experiment.model_names)

    def test_models_outside_the_podium_keep_the_default_label_color(self):
        fig = LeaderboardPlot().figure(make_experiment_result(n_models=5, n_folds=2))

        colors = [label.get_color() for label in fig.axes[0].get_yticklabels()]
        assert DARK_THEME["text"] in colors

    def test_falls_back_to_a_placeholder_when_there_is_no_data(self):
        fig = LeaderboardPlot().figure(ExperimentResult([make_run_result(randomization=("SVRC", "gene_expression"))]))

        assert len(fig.axes) == 1
        assert fig.axes[0].texts[0].get_text() == "No data available for leaderboard"

    def test_models_without_a_pcc_value_are_dropped_from_that_panel_only(self):
        result = ExperimentResult(
            [
                make_run_result(model_name="WithPcc", fold_index=i, metrics={"Pearson": 0.5, "RMSE": 1.0})
                for i in range(2)
            ]
            + [make_run_result(model_name="NoPcc", fold_index=i, metrics={"RMSE": 2.0}) for i in range(2)]
        )
        fig = LeaderboardPlot().figure(result)

        assert {label.get_text() for label in fig.axes[0].get_yticklabels()} == {"WithPcc"}
        assert {label.get_text() for label in fig.axes[1].get_yticklabels()} == {"WithPcc", "NoPcc"}

    def test_skips_with_a_warning_when_no_metric_has_a_finite_value(self, caplog):
        result = ExperimentResult(
            [make_run_result(model_name="A", fold_index=i, metrics={"MSE": 0.5}) for i in range(2)]
        )
        with caplog.at_level(logging.WARNING, logger="drevalpy.visualization.plots.leaderboard"):
            fig = LeaderboardPlot().figure(result)

        assert fig.axes[0].texts[0].get_text() == "No data available for leaderboard"
        assert any("no finite Pearson/RMSE values" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "split_mode, n_folds, subtitle",
        [
            ("LSO", 3, "3-Fold Leave-Sample-Out Cross Validation"),
            ("LStO", 3, "Leave-Study-Out Cross Validation"),
        ],
    )
    def test_the_subtitle_names_the_split_and_the_fold_count_where_it_applies(self, split_mode, n_folds, subtitle):
        fig = LeaderboardPlot().figure(make_experiment_result(n_models=3, n_folds=n_folds, split_mode=split_mode))

        texts = [t.get_text() for t in fig.texts]
        assert any(t.endswith(subtitle) for t in texts)
        if split_mode == "LStO":
            assert not any("-Fold" in t for t in texts)

    def test_a_large_experiment_gets_a_taller_canvas(self):
        fig = LeaderboardPlot().figure(make_experiment_result(n_models=40, n_folds=2))

        assert fig.get_size_inches()[1] > 12.0

    def test_leaves_the_global_rcparams_untouched_and_the_figure_dark(self, experiment, tmp_path):
        before = dict(plt.rcParams)

        fig = LeaderboardPlot().figure(experiment)
        fig.savefig(tmp_path / "leaderboard.png")

        assert dict(plt.rcParams) == before
        assert fig.get_facecolor()[:3] == matplotlib.colors.to_rgb(DARK_THEME["background"])
        assert fig.axes[0].get_facecolor()[:3] == matplotlib.colors.to_rgb(DARK_THEME["background"])


COLUMNS = [
    "model",
    "PCC",
    "PCC_std",
    "RMSE",
    "RMSE_std",
    "Pearson",
    "Pearson_std",
    "Pearson_per_drug",
    "Pearson_per_drug_std",
    "is_baseline",
    "is_transductive",
]


def _run(model: str, fold: int, seed: int, *, noise: float = 0.5) -> RunResult:
    rng = np.random.default_rng(seed)
    drugs = np.repeat([f"D{i}" for i in range(4)], 6).astype(object)
    samples = np.tile([f"S{i}" for i in range(6)], 4).astype(object)
    truth = rng.normal(size=24) + np.repeat([0.0, 2.0, 4.0, 6.0], 6)
    predictions = truth + rng.normal(scale=noise, size=24)
    return RunResult(
        identity=RunIdentity(
            model_name=model, dataset_name="D", split_mode="LSO", fold_index=fold, fold_id=f"fold_{fold}"
        ),
        predictions=predictions,
        ground_truth=truth,
        sample_ids=samples,
        drug_ids=drugs,
        metrics=evaluate(predictions, truth),
    )


def _per_drug_pearson(run: RunResult) -> float:
    return float(
        np.mean(
            [
                np.corrcoef(run.predictions[run.drug_ids == drug], run.ground_truth[run.drug_ids == drug])[0, 1]
                for drug in np.unique(run.drug_ids)
            ]
        )
    )


@pytest.fixture
def noisy_experiment() -> ExperimentResult:
    runs = [
        _run(name, fold, seed=10 * index + fold, noise=noise)
        for index, (name, noise) in enumerate([(REFERENCE_MODEL, 2.0), ("ElasticNet", 1.0), ("RandomForest", 0.4)])
        for fold in range(3)
    ]
    return ExperimentResult(runs)


def _runs_of(noisy_experiment: ExperimentResult, name: str) -> list[RunResult]:
    return next(m for m in noisy_experiment.models if m.model_name == name).runs


class TestUnnormalized:
    def test_schema_ordering_and_baseline_flags(self, noisy_experiment):
        df = build_leaderboard_df(noisy_experiment)

        assert list(df.columns) == COLUMNS
        assert len(df) == len(noisy_experiment.models)
        assert df["PCC"].is_monotonic_decreasing
        assert df["Pearson"].tolist() == df["PCC"].tolist()
        flags = df.set_index("model")["is_baseline"]
        assert bool(flags[REFERENCE_MODEL]) is True
        assert bool(flags["ElasticNet"]) is False

    def test_means_and_sample_std_are_taken_over_folds(self, noisy_experiment):
        row = build_leaderboard_df(noisy_experiment).set_index("model").loc["ElasticNet"]
        runs = _runs_of(noisy_experiment, "ElasticNet")
        pearson = [r.metrics["Pearson"] for r in runs]

        assert row["PCC"] == pytest.approx(np.mean(pearson))
        assert row["PCC_std"] == pytest.approx(np.std(pearson, ddof=1))
        assert row["RMSE"] == pytest.approx(np.mean([r.metrics["RMSE"] for r in runs]))

    def test_per_drug_pearson_averages_the_drugs_then_the_folds(self, noisy_experiment):
        row = build_leaderboard_df(noisy_experiment).set_index("model").loc["RandomForest"]
        per_fold = [_per_drug_pearson(r) for r in _runs_of(noisy_experiment, "RandomForest")]

        assert row["Pearson_per_drug"] == pytest.approx(np.mean(per_fold))
        assert row["Pearson_per_drug_std"] == pytest.approx(np.std(per_fold, ddof=1))

    def test_single_fold_models_get_a_zero_standard_deviation(self):
        df = build_leaderboard_df(ExperimentResult([_run("Solo", 0, seed=1)]))

        assert df.filter(like="_std").iloc[0].tolist() == [0.0] * 4

    def test_a_constant_prediction_within_every_drug_scores_zero_per_drug(self):
        run = _run("Constant", 0, seed=2)
        run.predictions = np.repeat(run.ground_truth[::6], 6)

        df = build_leaderboard_df(ExperimentResult([run]))

        assert df["Pearson_per_drug"].iloc[0] == 0.0
        assert df["Pearson_per_drug_std"].iloc[0] == 0.0

    def test_randomized_runs_are_excluded_and_all_randomized_gives_the_empty_schema(self):
        randomized = make_run_result(model_name="RandomForest", randomization=("SVRC", "gene_expression"))
        result = ExperimentResult(
            [
                make_run_result(model_name="ElasticNet", fold_index=0),
                make_run_result(model_name="ElasticNet", fold_index=1),
                randomized,
            ]
        )

        assert build_leaderboard_df(result)["model"].tolist() == ["ElasticNet"]
        empty = build_leaderboard_df(ExperimentResult([randomized]))
        assert empty.empty
        assert list(empty.columns) == COLUMNS

    def test_reads_the_plain_pearson_key_and_a_missing_metric_becomes_nan(self):
        result = ExperimentResult([make_run_result(metrics={"Pearson": 0.9, "RMSE": 1.0})])
        missing = ExperimentResult([make_run_result(metrics={"MSE": 0.5})])

        assert build_leaderboard_df(result)["PCC"].tolist() == [pytest.approx(0.9)]
        assert build_leaderboard_df(missing)["PCC"].isna().all()


class TestNormalized:
    """After ``normalize()`` the runs hold residuals; RMSE and raw Pearson come from ``raw_metrics``."""

    @pytest.fixture
    def df(self, noisy_experiment):
        return build_leaderboard_df(noisy_experiment.normalize(REFERENCE_MODEL)).set_index("model")

    def test_pcc_is_normalized_while_rmse_and_raw_pearson_are_unnormalized(self, df, noisy_experiment):
        normalized_runs = _runs_of(noisy_experiment.normalize(REFERENCE_MODEL), "ElasticNet")
        runs = _runs_of(noisy_experiment, "ElasticNet")

        assert df.loc["ElasticNet", "PCC"] == pytest.approx(np.mean([r.metrics["Pearson"] for r in normalized_runs]))
        assert df.loc["ElasticNet", "RMSE"] == pytest.approx(np.mean([r.metrics["RMSE"] for r in runs]))
        assert df.loc["ElasticNet", "Pearson"] == pytest.approx(np.mean([r.metrics["Pearson"] for r in runs]))
        assert df["PCC"].notna().all()

    def test_per_drug_pearson_is_of_the_unnormalized_predictions(self, df, noisy_experiment):
        for name in ("RandomForest", REFERENCE_MODEL):
            expected = np.mean([_per_drug_pearson(r) for r in _runs_of(noisy_experiment, name)])
            assert df.loc[name, "Pearson_per_drug"] == pytest.approx(expected)

    def test_the_reference_model_is_a_baseline_with_zero_normalized_pcc_and_its_own_rmse(self, df, noisy_experiment):
        reference = df.loc[REFERENCE_MODEL]
        runs = _runs_of(noisy_experiment, REFERENCE_MODEL)

        assert bool(reference["is_baseline"]) is True
        assert reference["PCC"] == reference["PCC_std"] == 0.0
        assert reference["RMSE"] == pytest.approx(np.mean([r.metrics["RMSE"] for r in runs]))

    def test_runs_without_raw_metrics_leave_raw_pearson_and_per_drug_empty(self, noisy_experiment):
        normalized = noisy_experiment.normalize(REFERENCE_MODEL)
        for model in normalized.models:
            model.runs = [dataclasses.replace(r, raw_metrics={}, raw_per_drug_pearson=None) for r in model.runs]
        all_runs = [run for model in normalized.models for run in model.runs]
        normalized = ExperimentResult(
            all_runs, normalized.failures, normalized_by=normalized.normalized_by, reference_runs=()
        )

        df = build_leaderboard_df(normalized)

        assert df["Pearson"].isna().all()
        assert df["Pearson_per_drug"].isna().all()
        assert df["RMSE"].notna().all()


class TestGradientCharColors:
    def test_single_character_avoids_a_zero_division_and_empty_title_yields_nothing(self):
        assert gradient_char_colors("X") == ["#14b8a6"]
        assert gradient_char_colors("") == []


class TestGetTestModeName:
    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            ("LDO", "3-Fold Leave-Drug-Out Cross Validation"),
            ("CROSS_STUDY", "CROSS_STUDY"),
        ],
    )
    def test_known_modes_are_spelled_out_with_the_fold_count_and_unknown_ones_pass_through(self, mode, expected):
        assert get_test_mode_name(mode, 3) == expected


class TestAxisBounds:
    def test_bounds_stay_finite_when_every_value_is_nan(self):
        left, right = axis_bounds(np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))

        assert np.isfinite([left, right]).all()
        assert left < right

    def test_a_nan_standard_deviation_is_treated_as_zero(self):
        assert axis_bounds(np.array([1.0]), np.array([np.nan])) == axis_bounds(np.array([1.0]), np.array([0.0]))

    def test_a_single_zero_value_still_yields_an_ordered_axis(self):
        left, right = axis_bounds(np.array([0.0]), np.array([0.0]))

        assert left < right


def _experiment_with_transductive(*names: str) -> ExperimentResult:
    """Four models over three folds; the best one by ``seed`` order is made transductive when named."""
    return ExperimentResult(
        [
            make_run_result(
                model_name=name,
                fold_index=fold,
                seed=index * 100 + fold,
                execution={"transductive": name in names} if name != "Unknown" else None,
            )
            for index, name in enumerate(["ElasticNet", "RandomForest", "SVR", "GB"])
            for fold in range(3)
        ]
    )


def _medal_labels(ax) -> list[str]:
    """The model names that carry a medal glyph in the panel, best first."""
    medals = {"①", "②", "③"}
    ys = {text.get_position()[1] for text in ax.texts if text.get_text() in medals}
    return [label.get_text() for label in ax.get_yticklabels() if label.get_position()[1] in ys]


class TestTransductive:
    def test_the_table_flags_models_recorded_as_transductive_only(self):
        result = _experiment_with_transductive("SVR")

        flags = build_leaderboard_df(result).set_index("model")["is_transductive"]

        assert flags.to_dict() == {"ElasticNet": False, "RandomForest": False, "SVR": True, "GB": False}
        assert flags.dtype == bool

    def test_a_model_that_records_nothing_counts_as_inductive(self):
        result = ExperimentResult([make_run_result(model_name="A", fold_index=0, execution={})])

        assert build_leaderboard_df(result)["is_transductive"].tolist() == [False]

    def test_mark_hatches_the_transductive_bars_and_adds_a_legend_entry(self):
        fig = LeaderboardPlot().figure(_experiment_with_transductive("SVR"))

        hatched = [patch for patch in fig.axes[0].patches if patch.get_hatch()]
        assert len(hatched) == 1
        assert hatched[0].get_hatch() == "//"
        assert "Transductive" in [text.get_text() for text in fig.legends[0].get_texts()]

    def test_the_legend_has_no_transductive_entry_without_a_transductive_model(self):
        fig = LeaderboardPlot().figure(_experiment_with_transductive())

        assert "Transductive" not in [text.get_text() for text in fig.legends[0].get_texts()]
        assert not any(patch.get_hatch() for patch in fig.axes[0].patches)

    def test_medals_skip_transductive_models_and_go_to_the_best_inductive_ones(self):
        df = build_leaderboard_df(_experiment_with_transductive("ElasticNet", "RandomForest"))
        fig = LeaderboardPlot().figure(_experiment_with_transductive("ElasticNet", "RandomForest"))

        medalled = _medal_labels(fig.axes[0])

        assert len(medalled) == 2
        assert set(medalled) == {"SVR", "GB"}
        assert set(df["model"]) == {"ElasticNet", "RandomForest", "SVR", "GB"}

    def test_exclude_drops_the_transductive_models(self):
        fig = LeaderboardPlot("exclude").figure(_experiment_with_transductive("SVR"))

        assert {label.get_text() for label in fig.axes[0].get_yticklabels()} == {"ElasticNet", "RandomForest", "GB"}
        assert "Transductive" not in [text.get_text() for text in fig.legends[0].get_texts()]

    def test_exclude_of_an_experiment_of_only_transductive_models_gives_the_placeholder(self):
        fig = LeaderboardPlot("exclude").figure(
            _experiment_with_transductive("ElasticNet", "RandomForest", "SVR", "GB")
        )

        assert fig.axes[0].texts[0].get_text() == "No data available for leaderboard"

    def test_separate_ranks_the_two_kinds_in_blocks_of_their_own(self):
        fig = LeaderboardPlot("separate").figure(_experiment_with_transductive("SVR", "GB"))

        axes = _visible_axes(fig)
        first, second = axes[0], axes[len(axes) // 2]
        assert first.get_title().startswith("Inductive: ")
        assert second.get_title().startswith("Transductive: ")
        assert {label.get_text() for label in first.get_yticklabels()} == {"ElasticNet", "RandomForest"}
        assert {label.get_text() for label in second.get_yticklabels()} == {"SVR", "GB"}

    def test_separate_without_a_transductive_model_draws_one_block(self):
        fig = LeaderboardPlot("separate").figure(_experiment_with_transductive())

        assert all(ax.get_title().startswith("Inductive: ") for ax in _visible_axes(fig))

    def test_an_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="not a valid TransductiveMode"):
            LeaderboardPlot("hide")
