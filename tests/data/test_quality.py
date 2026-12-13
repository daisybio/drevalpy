"""Tests for :mod:`drevalpy.data.quality`; threshold checks are parametrized over the rules of its fields."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from drevalpy.curation._metrics import REGULATION_ENCODING
from drevalpy.data import synthetic
from drevalpy.data.quality import ALPHA, FC_LIM, IC50_RANGE_FACTOR, CurveQuality
from drevalpy.data.splitters import observed_mask
from tests._fake_dataset import FakeResponseDataset


def _mask(dataset: FakeResponseDataset, **options) -> np.ndarray:
    return CurveQuality(**options).mask(dataset)


#: Threshold field of CurveQuality -> (layer, passing comparison, optional transform).
_RULES = {f.name: f.metadata["rule"] for f in fields(CurveQuality) if "rule" in f.metadata}

_SHAPE = (2, 3)

#: Every check the default rule runs, switched off.
_DEFAULTS_OFF: dict[str, None] = dict.fromkeys(CurveQuality().to_metadata())

#: A tested range that every concentration lies in, so the range checks of the default rule keep every pair.
_UNBOUNDED_RANGE = {"min_concentration": np.zeros(_SHAPE), "max_concentration": np.full(_SHAPE, np.inf)}

_PASSING: dict[str, float] = {
    "min_relevance_score": 9.0,
    "min_abs_fold_change": -2.0,
    "max_p_value": 1e-9,
    "min_log_p_value": 9.0,
    "min_f_value": 400.0,
    "min_f_value_sam": 80.0,
    "min_r2": 0.99,
    "max_rmse": 0.02,
    "min_signal_quality": 1.0,
    "min_abs_slope": 3.0,
    "max_abs_slope": 3.0,
    "min_front": 1.0,
    "max_back": 0.05,
    "min_pec50": 6.0,
    "max_pec50": 6.0,
}

_THRESHOLDS: dict[str, tuple[float, float]] = {
    "min_relevance_score": (9.0, 9.5),
    "min_abs_fold_change": (2.0, 2.5),
    "max_p_value": (1e-9, 1e-12),
    "min_log_p_value": (9.0, 9.5),
    "min_f_value": (400.0, 500.0),
    "min_f_value_sam": (80.0, 100.0),
    "min_r2": (0.99, 0.995),
    "max_rmse": (0.02, 0.01),
    "min_signal_quality": (1.0, 1.5),
    "min_abs_slope": (3.0, 3.5),
    "max_abs_slope": (3.0, 2.5),
    "min_front": (1.0, 1.5),
    "max_back": (0.05, 0.01),
    "min_pec50": (6.0, 6.5),
    "max_pec50": (6.0, 5.5),
}


def _fake(layers: dict[str, np.ndarray], response: np.ndarray | None = None) -> FakeResponseDataset:
    """A fake holding exactly *layers*; *response* backs ``pEC50`` and defaults to a constant 6.0."""
    return FakeResponseDataset(np.full(_SHAPE, 6.0) if response is None else response, layers=layers)


def _dataset_for(option: str, value: float) -> FakeResponseDataset:
    layer, _comparison, _transform = _RULES[option]
    matrix = np.full(_SHAPE, value)
    if layer == "pEC50":
        return _fake({}, response=matrix)
    return _fake({layer: matrix})


def _only(option: str, threshold: float) -> dict[str, float | None]:
    return {**_DEFAULTS_OFF, option: threshold}


def _passing_dataset() -> FakeResponseDataset:
    layers: dict[str, np.ndarray] = dict(_UNBOUNDED_RANGE)
    for option, value in _PASSING.items():
        layer, _comparison, _transform = _RULES[option]
        if layer != "pEC50":
            layers[layer] = np.full(_SHAPE, value)
    return _fake(layers)


def _both(extra: dict[str, np.ndarray] | None = None, relevance: float | np.ndarray = 9.0) -> FakeResponseDataset:
    layers = {"relevance_score": np.broadcast_to(relevance, _SHAPE), "fold_change": np.full(_SHAPE, -2.0)}
    return _fake({**layers, **_UNBOUNDED_RANGE, **(extra or {})})


@pytest.mark.parametrize("option", sorted(_RULES))
def test_every_option_keeps_at_the_boundary_drops_when_violated_is_off_by_default_and_fails_closed_on_nan(
    option: str,
) -> None:
    satisfied, violated = _THRESHOLDS[option]
    dataset = _dataset_for(option, _PASSING[option])

    assert _mask(dataset, **_only(option, satisfied)).all()
    assert not _mask(dataset, **_only(option, violated)).any()
    assert _mask(dataset, **_DEFAULTS_OFF).all()
    assert not _mask(_dataset_for(option, np.nan), **_only(option, satisfied)).any()


def test_the_default_rule_consults_only_relevance_score_fold_change_and_the_tested_range() -> None:
    assert _mask(_both()).all()


def test_every_threshold_field_has_a_test_case() -> None:
    assert set(_RULES) == set(_PASSING) == set(_THRESHOLDS)


def test_the_default_thresholds_are_minus_log10_alpha_and_fc_lim() -> None:
    assert (ALPHA, FC_LIM) == (0.05, 0.45)
    cut = -np.log10(ALPHA)
    relevance = _mask(_both(relevance=np.array([[cut, cut * 0.999, 0.0]] * 2)))
    fold_change = np.array([[0.45, -0.45, 0.44]] * 2)
    fold = _mask(_fake({"relevance_score": np.full(_SHAPE, 9.0), "fold_change": fold_change, **_UNBOUNDED_RANGE}))

    assert relevance.tolist() == [[True, False, False]] * 2
    assert fold.tolist() == [[True, True, False]] * 2


def test_a_nan_in_one_metric_does_not_condemn_the_others() -> None:
    mask = _mask(_both(relevance=np.array([[9.0, np.nan, 9.0]] * 2)))

    assert mask.tolist() == [[True, False, True]] * 2


def test_options_are_anded_and_a_passing_dataset_survives_all_of_them() -> None:
    mask = _mask(_both({"R2": np.array([[0.99, 0.5, 0.99]] * 2)}), min_r2=0.9)

    assert mask.tolist() == [[True, False, True]] * 2
    assert _mask(_passing_dataset(), **{option: _THRESHOLDS[option][0] for option in _RULES}).all()


def test_disabling_everything_keeps_every_pair_even_with_no_layers() -> None:
    mask = _mask(_fake({}), **_DEFAULTS_OFF)

    assert mask.shape == _SHAPE
    assert mask.all()


def test_a_requested_layer_that_is_absent_raises_and_an_unused_one_may_be_absent() -> None:
    with pytest.raises(KeyError, match="fold_change"):
        _mask(_fake({"relevance_score": np.full(_SHAPE, 9.0)}))
    with pytest.raises(TypeError):
        _mask(_fake({}), min_nonsense=1.0)


class TestRegulation:
    def _dataset(self) -> FakeResponseDataset:
        up, down, not_ = (REGULATION_ENCODING[label] for label in ("up", "down", "not"))
        return _both({"regulation": np.array([[up, down, not_], [np.nan, down, not_]], dtype=float)})

    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            (["up"], [[True, False, False], [False, False, False]]),
            (["down"], [[False, True, False], [False, True, False]]),
            (["not"], [[False, False, True], [False, False, True]]),
            (["up", "down"], [[True, True, False], [False, True, False]]),
        ],
    )
    def test_labels_select_the_matching_pairs_and_an_undetermined_curve_is_in_no_category(
        self, labels: list[str], expected: list[list[bool]]
    ) -> None:
        mask = _mask(self._dataset(), **_DEFAULTS_OFF, regulation=labels)

        assert mask.tolist() == expected

    def test_an_unknown_label_is_rejected_on_construction_listing_the_valid_ones(self) -> None:
        with pytest.raises(ValueError, match="sideways"):
            CurveQuality(regulation=["sideways"])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="up.*down.*not"):
            CurveQuality(regulation=["bogus"])  # type: ignore[list-item]

    def test_the_default_rule_reproduces_curvecurators_verdict(self) -> None:
        rng = np.random.default_rng(20260814)
        shape = (16, 8)
        relevance = rng.uniform(0.0, 5.0, size=shape)
        fold_change = rng.uniform(-3.0, 1.0, size=shape)
        regulated = (relevance >= -np.log10(0.05)) & (np.abs(fold_change) >= 0.45)
        regulation = np.where(regulated, np.sign(fold_change), 0.0)
        dataset = _fake(
            {
                "relevance_score": relevance,
                "fold_change": fold_change,
                "regulation": regulation,
                "min_concentration": np.zeros(shape),
                "max_concentration": np.full(shape, np.inf),
            },
            response=np.full(shape, 6.0),
        )

        mask = _mask(dataset)

        assert mask.tolist() == regulated.tolist()
        assert mask.tolist() == (regulation != 0).tolist()


def test_the_mask_matches_the_response_matrix_and_does_not_mutate_the_dataset() -> None:
    dataset = _passing_dataset()
    before = {name: dataset.get_response_layer(name).copy() for name in dataset.response_layer_names()}
    mask = _mask(dataset)

    assert mask.shape == dataset.response_matrix.shape
    assert mask.dtype == np.bool_
    assert all(np.array_equal(dataset.get_response_layer(name), values) for name, values in before.items())


class TestRangeChecks:
    """The range checks judge the measure itself, so each one applies only to the measures it is."""

    _LOW, _HIGH = 1.0, 100.0
    _RANGE_ONLY: dict[str, float | None] = {"min_relevance_score": None, "min_abs_fold_change": None}

    def _dataset(self, measure: str, values_um: list[float], low: float = _LOW) -> FakeResponseDataset:
        """A one-row fake whose *measure* holds *values_um* (µM), tested over *low* to :attr:`_HIGH` µM."""
        to_measure = {"IC50": np.asarray, "LN_IC50": np.log, "EC50": np.asarray, "pEC50": lambda v: 6.0 - np.log10(v)}
        response = to_measure[measure](np.array([values_um], dtype=np.float64))
        shape = response.shape
        layers = {"min_concentration": np.full(shape, low), "max_concentration": np.full(shape, self._HIGH)}
        dataset = FakeResponseDataset(response, layers=layers)
        dataset.measure = measure
        dataset.x_measure = measure
        return dataset

    @pytest.mark.parametrize("measure", ["IC50", "LN_IC50"])
    def test_an_ic50_is_kept_within_ten_times_the_tested_range(self, measure: str) -> None:
        assert IC50_RANGE_FACTOR == 10.0
        values = [0.2, 5.0, 900.0, 0.05, 2000.0]

        mask = _mask(self._dataset(measure, values), **self._RANGE_ONLY)

        assert mask.tolist() == [[True, True, True, False, False]]

    @pytest.mark.parametrize("measure", ["EC50", "pEC50"])
    def test_an_ec50_is_kept_only_inside_the_tested_range(self, measure: str) -> None:
        values = [1.5, 5.0, 90.0, 0.5, 200.0]

        mask = _mask(self._dataset(measure, values), **self._RANGE_ONLY)

        assert mask.tolist() == [[True, True, True, False, False]]

    def test_a_measure_that_is_no_concentration_reads_no_range(self) -> None:
        dataset = FakeResponseDataset(np.array([[0.4, 0.9]]), layers={})
        dataset.measure = dataset.x_measure = "AUC"

        assert _mask(dataset, **self._RANGE_ONLY).all()

    def test_a_pair_without_a_tested_range_fails(self) -> None:
        dataset = self._dataset("LN_IC50", [5.0, 5.0], low=np.nan)

        assert not _mask(dataset, **self._RANGE_ONLY).any()

    def test_a_switched_off_check_keeps_the_pairs_it_would_drop_and_reads_no_range(self) -> None:
        dataset = self._dataset("EC50", [0.5, 200.0])
        unranged = FakeResponseDataset(np.array([[0.5, 200.0]]), layers={})
        unranged.measure = unranged.x_measure = "EC50"

        assert _mask(dataset, **self._RANGE_ONLY, max_ec50_range_factor=None).all()
        assert _mask(unranged, **self._RANGE_ONLY, max_ec50_range_factor=None).all()
        assert _mask(dataset, **self._RANGE_ONLY, max_ec50_range_factor=10.0).all()

    def test_off_switches_the_range_checks_off_too(self) -> None:
        assert CurveQuality.off().mask(self._dataset("pEC50", [0.5, 200.0])).all()


class TestCurveQuality:
    def test_off_keeps_exactly_the_finite_responses_even_after_the_quality_layers_are_removed(self) -> None:
        explicit = _fake({}, response=np.array([[6.0, np.nan, 5.0], [np.inf, 7.0, 6.5]]))
        dataset = synthetic(low_quality_fraction=0.3)
        for name in dataset.response_layer_names():
            if name != "LN_IC50":
                del dataset.response.layers[name]

        assert CurveQuality.off().mask(explicit).all()
        np.testing.assert_array_equal(
            observed_mask(explicit, CurveQuality.off()), [[True, False, True], [False, True, True]]
        )
        with pytest.raises(KeyError):
            CurveQuality().mask(dataset)
        np.testing.assert_array_equal(observed_mask(dataset, CurveQuality.off()), np.isfinite(dataset.response_matrix))
        assert CurveQuality.off().to_metadata() == {}

    def test_custom_thresholds_are_applied_on_top_of_the_defaults(self) -> None:
        dataset = _both({"R2": np.array([[0.99, 0.5, 0.99]] * 2)})

        np.testing.assert_array_equal(CurveQuality(min_r2=0.9).mask(dataset), [[True, False, True]] * 2)

    def test_the_rule_stores_regulation_sorted_and_deduplicated(self) -> None:
        assert CurveQuality(regulation={"up", "down"}).regulation == ("down", "up")  # type: ignore[arg-type]
        assert CurveQuality(regulation=["up", "up"]).regulation == ("up",)  # type: ignore[arg-type]


class TestMetadata:
    def test_default_metadata_holds_only_the_default_thresholds_and_range_factors(self) -> None:
        assert CurveQuality().to_metadata() == {
            "min_relevance_score": 1.3010299956639813,
            "min_abs_fold_change": 0.45,
            "max_ic50_range_factor": 10.0,
            "max_ec50_range_factor": 1.0,
        }
