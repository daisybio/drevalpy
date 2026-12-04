"""Tests for ``drevalpy.evaluation._scoring``: pooled scores, per-group scores and their mean."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from drevalpy.evaluation import Metric, PerGroupScores, evaluate, evaluate_per_group
from drevalpy.evaluation._scoring import run_per_group_score
from tests.synthetic import make_run_result

CORRELATIONS = ["Pearson", "Spearman", "Kendall"]
FIT_AND_CORRELATIONS = ["R^2", *CORRELATIONS]


def test_evaluate() -> None:
    predictions = np.array([1, 2, 3, 4, 5])
    response = np.array([1.1, 2.2, 3.3, 4.4, 5.5])

    results = evaluate(predictions, response, ["MSE", "RMSE", "MAE", "R^2"])

    assert np.isclose(results["MSE"], mean_squared_error(predictions, response))
    assert np.isclose(results["RMSE"], np.sqrt(mean_squared_error(predictions, response)))
    assert np.isclose(results["MAE"], mean_absolute_error(predictions, response))
    assert np.isclose(results["R^2"], r2_score(y_pred=predictions, y_true=response))


def test_evaluate_accepts_a_single_name_a_single_member_and_an_iterable() -> None:
    predictions, response = np.array([1.0, 2.0, 4.0]), np.array([1.0, 3.0, 4.0])
    expected = evaluate(predictions, response)

    assert evaluate(predictions, response, "Pearson") == {"Pearson": expected["Pearson"]}
    assert evaluate(predictions, response, Metric.PEARSON) == {"Pearson": expected["Pearson"]}
    assert evaluate(predictions, response, (metric for metric in (Metric.MAE, "RMSE"))) == {
        "MAE": expected["MAE"],
        "RMSE": expected["RMSE"],
    }
    assert list(evaluate(predictions, response, [Metric.KENDALL, Metric.MSE])) == ["Kendall", "MSE"]


def test_evaluate_without_a_usable_pair_scores_nothing() -> None:
    assert evaluate(np.array([np.nan, np.nan]), np.array([1.0, 2.0]), ["RMSE"]) == {}


def test_an_unknown_metric_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown metric 'nope'. Available: MSE, RMSE"):
        evaluate(np.array([1.0, 2.0]), np.array([1.0, 2.0]), ["MSE", "nope"])


@pytest.mark.parametrize("metric, expected", [("MSE", 6.25), ("RMSE", 2.5), ("MAE", 2.5)])
def test_error_metrics_score_one_jointly_valid_pair(metric, expected):
    assert evaluate(np.array([1.5, np.nan, 2.0]), np.array([4.0, 1.0, np.nan]), metric)[metric] == expected


def test_fit_and_correlations_require_two_jointly_valid_pairs() -> None:
    scores = evaluate(np.array([1.5, np.nan]), np.array([4.0, 1.0]), FIT_AND_CORRELATIONS)

    assert all(np.isnan(scores[metric]) for metric in FIT_AND_CORRELATIONS)
    assert evaluate(np.array([1.0, 2.0]), np.array([1.0, 3.0]), "R^2") == {"R^2": pytest.approx(0.5)}


def test_a_constant_response_is_undefined_even_for_a_constant_prediction() -> None:
    for predictions in (np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])):
        scores = evaluate(predictions, np.array([5.0, 5.0, 5.0]), FIT_AND_CORRELATIONS)
        assert all(np.isnan(scores[metric]) for metric in FIT_AND_CORRELATIONS)


def test_a_constant_response_leaves_the_error_metrics_defined() -> None:
    scores = evaluate(np.array([4.0, 5.0, 8.0]), np.array([5.0, 5.0, 5.0]), ["MSE", "MAE"])

    assert scores == {"MSE": pytest.approx(10 / 3), "MAE": pytest.approx(4 / 3)}


def test_a_constant_prediction_scores_zero_for_a_correlation_and_keeps_the_r2_formula() -> None:
    response = np.array([1.0, 2.0, 4.0])
    predictions = np.full(3, 2.0)

    scores = evaluate(predictions, response, FIT_AND_CORRELATIONS)

    assert [scores[metric] for metric in CORRELATIONS] == [0.0, 0.0, 0.0]
    assert scores["R^2"] == pytest.approx(r2_score(response, predictions))


@pytest.mark.parametrize("predictions, targets", [(np.ones(2), np.ones(3)), (np.ones((2, 1)), np.ones(2))])
def test_scoring_rejects_alignment_errors(predictions, targets):
    with pytest.raises(ValueError, match="one-dimensional and equally long"):
        evaluate(predictions, targets)


@pytest.fixture(scope="module")
def pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels, predictions and response of six groups, with ties in both variables."""
    rng = np.random.default_rng(3)
    labels = np.repeat([f"D{i}" for i in range(6)], 15)
    response = np.round(rng.normal(size=labels.size), 1)
    predictions = np.round(response + rng.normal(size=labels.size), 1)
    return labels, predictions, response


class TestEvaluatePerGroup:
    def test_pairs_without_a_group_or_with_non_finite_values_are_dropped(self):
        labels = np.array(["A", "A", np.nan, "B", "B", np.nan, "B"], dtype=object)
        predictions = np.array([1.0, 2.0, 100.0, 1.0, 3.0, -100.0, np.nan])
        response = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 4.0])

        scores = evaluate_per_group(predictions, response, "MSE", labels=labels)

        assert scores.groups.tolist() == ["A", "B"]
        assert scores.n_pairs.tolist() == [2, 2]
        np.testing.assert_allclose(scores.values["MSE"], [0.0, 0.5])

    def test_labels_that_are_all_undefined_leave_no_groups(self):
        labels = np.array([np.nan, np.nan], dtype=object)

        scores = evaluate_per_group(np.array([1.0, 2.0]), np.array([1.0, 3.0]), "MSE", labels=labels)

        assert scores.groups.size == scores.n_pairs.size == scores.values["MSE"].size == 0
        assert np.isnan(scores.mean()["MSE"])
        assert scores.n_defined() == {"MSE": 0}

    def test_the_requested_metrics_are_the_only_ones_returned(self, pairs):
        labels, predictions, response = pairs

        scores = evaluate_per_group(predictions, response, ["RMSE", Metric.KENDALL], labels=labels)

        assert list(scores.values) == ["RMSE", "Kendall"]

    def test_an_unknown_metric_and_mismatched_lengths_are_rejected(self, pairs):
        labels, predictions, response = pairs
        with pytest.raises(ValueError, match="Unknown metric 'Nope'"):
            evaluate_per_group(predictions, response, ["Nope"], labels=labels)
        with pytest.raises(ValueError, match="equally long"):
            evaluate_per_group(np.array([1.0]), np.array([1.0, 2.0]), labels=np.array(["a", "b"]))
        with pytest.raises(ValueError, match="equally long"):
            evaluate_per_group(np.ones(2), np.ones(2), labels=np.array([["a", "b"]]))


class TestFixedGroupAxis:
    labels = np.array(["B", "B", "D", "D", "D", "Z"])
    predictions = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 5.0])
    response = np.array([1.0, 3.0, 2.0, 1.0, 4.0, 5.0])
    axis = np.array(["A", "B", "C", "D"])

    def test_groups_without_pairs_are_kept_and_pairs_off_the_axis_are_dropped(self):
        scores = evaluate_per_group(self.predictions, self.response, labels=self.labels, groups=self.axis)

        assert scores.groups.tolist() == ["A", "B", "C", "D"]
        assert scores.n_pairs.tolist() == [0, 2, 0, 3]
        for metric in Metric:
            values = scores.values[metric]
            assert np.isnan(values[[0, 2]]).all()
            assert np.isfinite(values[[1, 3]]).all()

    def test_scores_on_the_axis_equal_those_of_the_free_axis(self):
        free = evaluate_per_group(self.predictions, self.response, labels=self.labels)
        fixed = evaluate_per_group(self.predictions, self.response, labels=self.labels, groups=self.axis)

        assert free.groups.tolist() == ["B", "D", "Z"]
        for metric in Metric:
            np.testing.assert_array_equal(fixed.values[metric][[1, 3]], free.values[metric][[0, 1]])

    def test_two_models_share_the_axis_and_the_mean_skips_the_empty_groups(self):
        first = evaluate_per_group(self.predictions, self.response, "MSE", labels=self.labels, groups=self.axis)
        second = evaluate_per_group(self.response, self.response, "MSE", labels=self.labels, groups=self.axis)

        assert first.groups.tolist() == second.groups.tolist() == self.axis.tolist()
        assert first.n_defined() == {"MSE": 2}
        assert second.mean() == {"MSE": 0.0}

    def test_an_empty_axis_has_no_groups(self):
        scores = evaluate_per_group(self.predictions, self.response, "MSE", labels=self.labels, groups=np.array([]))

        assert scores.groups.size == scores.n_pairs.size == 0


class TestPerGroupScoresResult:
    scores = PerGroupScores(
        groups=np.array(["A", "B", "C"]),
        n_pairs=np.array([3, 1, 0]),
        values={"MSE": np.array([0.5, 1.5, np.nan]), "Pearson": np.array([np.nan, np.nan, np.nan])},
    )

    def test_mean_skips_undefined_groups_and_n_defined_counts_the_groups_behind_it(self):
        mean = self.scores.mean()

        assert mean["MSE"] == pytest.approx(1.0)
        assert np.isnan(mean["Pearson"])
        assert list(mean) == ["MSE", "Pearson"]
        assert self.scores.n_defined() == {"MSE": 2, "Pearson": 0}

    def test_a_zero_score_is_defined(self):
        scores = PerGroupScores(np.array(["A", "B"]), np.array([2, 2]), {"Pearson": np.array([0.0, 0.5])})

        assert scores.mean()["Pearson"] == pytest.approx(0.25)
        assert scores.n_defined() == {"Pearson": 2}


class TestUndefinedGroups:
    labels = np.repeat(["const_pred", "const_true", "varying", "single"], [4, 4, 4, 1])
    predictions = np.array([1.0] * 4 + [1.0, 2.0, 3.0, 4.0] + [1.0, 2.0, 4.0, 3.0] + [7.0])
    response = np.array([1.0, 2.0, 3.0, 4.0] + [2.0] * 4 + [1.0, 2.0, 3.0, 4.0] + [7.0])

    def test_the_data_decides_nan_and_a_constant_prediction_decides_zero(self):
        result = evaluate_per_group(self.predictions, self.response, labels=self.labels)
        scores = {metric: dict(zip(result.groups, values, strict=True)) for metric, values in result.values.items()}

        for group in ("const_true", "single"):
            assert all(np.isnan(scores[metric][group]) for metric in FIT_AND_CORRELATIONS), group
        assert [scores[metric]["const_pred"] for metric in CORRELATIONS] == [0.0, 0.0, 0.0]
        assert scores["R^2"]["const_pred"] == pytest.approx(1 - 14 / 5)
        assert all(np.isfinite(list(scores[metric].values())).all() for metric in ("MSE", "RMSE", "MAE"))
        assert scores["Pearson"]["varying"] == pytest.approx(0.8)


class TestAModelThatIsConstantInOneGroup:
    labels = np.array(["A"] * 4 + ["B"] * 4)
    response = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 6.0, 8.0])
    varying = np.array([1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    constant_in_a = np.array([2.0] * 4 + [5.0, 6.0, 7.0, 8.0])

    def test_the_constant_group_scores_zero_and_counts_in_the_mean(self):
        varying = evaluate_per_group(self.varying, self.response, labels=self.labels)
        constant = evaluate_per_group(self.constant_in_a, self.response, labels=self.labels)

        for metric in CORRELATIONS:
            assert constant.values[metric][0] == 0.0
            assert varying.values[metric][0] > 0.5
            assert constant.values[metric][1] == varying.values[metric][1]
            assert constant.mean()[metric] == pytest.approx(constant.values[metric][1] / 2)
        assert varying.n_defined() == constant.n_defined() == dict.fromkeys(Metric, 2)


class TestRunPerGroupScore:
    def test_averages_the_defined_drugs_of_a_run(self):
        run = make_run_result(n_pairs=20, n_drugs=4)
        per_drug = [
            np.corrcoef(run.predictions[run.drug_ids == d], run.ground_truth[run.drug_ids == d])[0, 1]
            for d in np.unique(run.drug_ids)
        ]

        assert run_per_group_score(run, "drug", "Pearson") == pytest.approx(np.mean(per_drug))

    def test_a_drug_with_a_constant_prediction_is_counted_as_zero(self):
        run = make_run_result(n_pairs=20, n_drugs=2)
        constant = run.drug_ids == "D_0"
        varying_score = run_per_group_score(run, "drug", "Pearson")
        only_d1 = np.corrcoef(run.predictions[~constant], run.ground_truth[~constant])[0, 1]
        run.predictions = np.where(constant, 0.5, run.predictions)

        assert run_per_group_score(run, "drug", "Pearson") == pytest.approx(only_d1 / 2)
        assert run_per_group_score(run, "drug", "Pearson") != varying_score

    def test_a_run_without_a_defined_group_is_nan_and_an_unknown_grouping_is_rejected(self):
        assert np.isnan(run_per_group_score(make_run_result(n_pairs=1, n_drugs=1, n_samples=1), "drug", "Pearson"))
        with pytest.raises(ValueError, match="Unknown grouping"):
            run_per_group_score(make_run_result(), "tissue", "Pearson")  # type: ignore[arg-type]
