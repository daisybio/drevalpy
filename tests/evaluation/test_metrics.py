"""Tests for ``drevalpy.evaluation._metrics``: ``Metric``, ``LibraryFunction`` and the undefined-score rule."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from drevalpy.evaluation import Metric, evaluate, evaluate_per_group
from drevalpy.evaluation._metrics import LibraryFunction, score_pairs
from drevalpy.evaluation._pairs import Pairs, is_constant

CORRELATIONS = [Metric.PEARSON, Metric.SPEARMAN, Metric.KENDALL]
ERRORS = [Metric.MSE, Metric.RMSE, Metric.MAE]

REFERENCES = {
    Metric.MSE: lambda pred, true: mean_squared_error(true, pred),
    Metric.RMSE: lambda pred, true: np.sqrt(mean_squared_error(true, pred)),
    Metric.MAE: lambda pred, true: mean_absolute_error(true, pred),
    Metric.R2: lambda pred, true: r2_score(true, pred),
    Metric.PEARSON: lambda pred, true: pearsonr(pred, true)[0],
    Metric.SPEARMAN: lambda pred, true: spearmanr(pred, true)[0],
    Metric.KENDALL: lambda pred, true: kendalltau(pred, true)[0],
}

N = 50_000
RESPONSE = np.arange(float(N))


def _score(metric: Metric, y_pred, y_true) -> float:
    return score_pairs(metric, Pairs.finite(y_pred, y_true))


def _scores_by_group(metric: Metric, y_pred, y_true, labels, groups=None) -> np.ndarray:
    return evaluate_per_group(y_pred, y_true, metric, labels=labels, groups=groups).values[metric.value]


@pytest.fixture(scope="module")
def grouped_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels, predictions and response of six groups of unequal size, with ties in both variables."""
    rng = np.random.default_rng(3)
    labels = np.repeat([f"D{i}" for i in range(6)], [5, 8, 15, 22, 40, 11])
    response = np.round(rng.normal(size=labels.size), 1)
    predictions = np.round(response + rng.normal(size=labels.size), 1)
    return labels, predictions, response


class TestMetric:
    def test_error_metrics_are_minimised_and_the_others_maximised(self) -> None:
        assert {metric: metric.direction for metric in Metric} == {
            metric: "min" if metric in ERRORS else "max" for metric in Metric
        }

    def test_a_function_of_an_unknown_library_raises(self) -> None:
        with pytest.raises(AssertionError):
            LibraryFunction("numpy", "mean")(np.array([1.0, 2.0]), np.array([1.0, 3.0]))  # type: ignore[arg-type]


class TestAgainstScipyAndSklearn:
    @pytest.mark.parametrize("offset", [0.0, 1e3], ids=["random", "offset-1e3"])
    def test_pooled_and_per_group_scores_match_the_reference(self, grouped_data, offset) -> None:
        labels, predictions, response = grouped_data
        predictions, response = predictions + offset, response + offset

        for metric, reference in REFERENCES.items():
            scores = _scores_by_group(metric, predictions, response, labels)
            for index in range(6):
                mask = labels == f"D{index}"
                expected = reference(predictions[mask], response[mask])
                assert scores[index] == pytest.approx(expected, rel=1e-9, abs=1e-12), metric
                assert _score(metric, predictions[mask], response[mask]) == pytest.approx(
                    expected, rel=1e-9, abs=1e-12
                ), metric
            assert evaluate(predictions, response, metric)[metric.value] == pytest.approx(
                reference(predictions, response), rel=1e-9, abs=1e-12
            ), metric


class TestUndefinedScores:
    """The split rule: the data decides ``NaN``, a constant prediction decides ``0.0`` for a correlation."""

    def test_no_pair_is_undefined_for_every_metric(self) -> None:
        for metric in Metric:
            assert np.isnan(_score(metric, [], [])), metric
            assert np.isnan(_score(metric, [np.nan], [1.0])), metric

    def test_two_pairs_are_scored(self) -> None:
        assert _score(Metric.R2, [1.0, 2.0], [1.0, 3.0]) == pytest.approx(0.5)
        assert [_score(metric, [1.0, 2.0], [1.0, 3.0]) for metric in CORRELATIONS] == pytest.approx([1.0, 1.0, 1.0])

    @pytest.mark.parametrize(
        ("predictions", "response"),
        [
            pytest.param([3.0, 1.0, 4.0, 2.0], [5.0] * 4, id="constant-response"),
            pytest.param([2.0] * 4, [1.0, 2.0, 3.0, 4.0], id="constant-prediction"),
            pytest.param([2.0] * 4, [5.0] * 4, id="both-constant"),
            pytest.param([3.0, 1.0, 4.0, 2.0], [1.0, 2.0, 4.0, 3.0], id="neither-constant"),
        ],
    )
    def test_the_verdict_does_not_depend_on_the_order_of_the_pairs(self, predictions, response) -> None:
        predictions, response = np.array(predictions), np.array(response)
        for metric in Metric:
            expected = _score(metric, predictions, response)
            for seed in range(10):
                order = np.random.default_rng(seed).permutation(len(predictions))
                np.testing.assert_allclose(_score(metric, predictions[order], response[order]), expected, atol=1e-12)

    @pytest.mark.parametrize(
        "series",
        [
            pytest.param(np.full(6, 3.0), id="constant"),
            pytest.param(np.array([0.0, 5e-7] * 3), id="zero-and-5e-7"),
            pytest.param(np.array([0.0, 2e-6] * 3), id="zero-and-2e-6"),
            pytest.param(1e5 + np.array([0.0, 1e-7] * 3), id="1e5-offset-tiny-range"),
            pytest.param(1e5 + np.array([0.0, 0.5] * 3), id="1e5-offset-half-range"),
            pytest.param(1e5 + np.array([0.0, 5.0] * 3), id="1e5-offset-wide-range"),
            pytest.param(-1e5 + np.array([0.0, 0.5] * 3), id="negative-1e5-offset"),
            pytest.param(np.arange(6.0), id="varying"),
        ],
    )
    def test_pooled_and_per_group_scores_agree_on_which_series_is_constant(self, series) -> None:
        varying = np.arange(6.0)
        constant = is_constant(series)
        rng = np.random.default_rng(0)
        labels = np.repeat([0, 1], 6)

        for metric in CORRELATIONS:
            for _ in range(10):
                order = rng.permutation(6)
                assert (_score(metric, series[order], varying[order]) == 0.0) == constant
                assert np.isnan(_score(metric, varying[order], series[order])) == constant

            grouped_prediction = _scores_by_group(
                metric, np.concatenate([series, varying]), np.tile(varying, 2), labels
            )
            grouped_response = _scores_by_group(metric, np.tile(varying, 2), np.concatenate([series, varying]), labels)
            assert grouped_prediction[0] == pytest.approx(_score(metric, series, varying), abs=1e-12)
            assert (grouped_prediction[0] == 0.0) == constant
            assert np.isnan(grouped_response[0]) == constant
            assert grouped_prediction[1] == pytest.approx(1.0)
            assert grouped_response[1] == pytest.approx(1.0)

    def test_scoring_degenerate_input_emits_no_warning(self) -> None:
        cases = [([], []), ([1.0], [2.0]), ([2.0] * 4, [1.0, 2.0, 3.0, 4.0]), ([1.0, 2.0, 3.0], [5.0] * 3)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for metric in Metric:
                for y_pred, y_true in cases:
                    _score(metric, y_pred, y_true)
                _scores_by_group(metric, [1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 5.0, 5.0], [0, 0, 1, 1], groups=np.arange(3))


class TestScorePairs:
    @pytest.mark.parametrize("metric", CORRELATIONS)
    def test_correlation_extremes(self, metric) -> None:
        uncorrelated = np.random.default_rng(0).permutation(RESPONSE)

        assert _score(metric, RESPONSE, RESPONSE) == pytest.approx(1.0, abs=1e-3)
        assert _score(metric, RESPONSE[::-1], RESPONSE) == pytest.approx(-1.0, abs=1e-3)
        assert _score(metric, uncorrelated, RESPONSE) == pytest.approx(0.0, abs=2e-2)
        assert _score(metric, np.ones(N), RESPONSE) == 0.0
