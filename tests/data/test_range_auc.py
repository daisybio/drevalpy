"""Tests for :mod:`drevalpy.data._range_auc`: the per-drug range rule and the harmonized AUC."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from drevalpy.data import _logistic, add_harmonized_auc
from drevalpy.data._range_auc import (
    COVARIANCES,
    ERRORS,
    HARMONIZED_ERROR_LAYER,
    HARMONIZED_HIGH,
    HARMONIZED_LAYER,
    HARMONIZED_LOW,
    PARAMETERS,
    REPLICATE_FITS_KEY,
    drug_ranges,
)
from drevalpy.errors import InvalidInputError


def _response(drugs: list[str], low: np.ndarray, high: np.ndarray) -> ad.AnnData:
    adata = ad.AnnData(X=np.zeros(low.shape, dtype=np.float32), var=pd.DataFrame(index=pd.Index(drugs)))
    adata.layers["min_concentration"] = low.astype(np.float32)
    adata.layers["max_concentration"] = high.astype(np.float32)
    return adata


def test_low_is_the_largest_median_minimum_and_high_the_smallest_median_maximum() -> None:
    first = _response(["a", "b"], np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 5.0]]), np.full((3, 2), 50.0))
    second = _response(["b", "a"], np.array([[2.0, 0.5], [2.0, 0.5]]), np.array([[10.0, 90.0], [10.0, 70.0]]))

    ranges = drug_ranges([first, second])

    assert list(ranges.index) == ["a", "b"]
    # a: minima medians 3 and 0.5, maxima medians 50 and 80
    assert ranges.loc["a", "low"] == 3.0
    assert ranges.loc["a", "high"] == 50.0
    # b: minima medians 5 and 2, maxima medians 50 and 10
    assert ranges.loc["b", "low"] == 5.0
    assert ranges.loc["b", "high"] == 10.0


def test_a_drug_of_one_input_gets_its_medians_and_the_index_is_the_union_in_first_seen_order() -> None:
    first = _response(["a"], np.array([[1.0], [3.0]]), np.array([[10.0], [30.0]]))
    second = _response(["c", "a"], np.array([[7.0, 2.0]]), np.array([[70.0, 20.0]]))

    ranges = drug_ranges([first, second])

    assert list(ranges.index) == ["a", "c"]
    assert ranges.loc["c"].tolist() == [7.0, 70.0]
    assert ranges.loc["a"].tolist() == [2.0, 20.0]


def test_non_finite_and_non_positive_values_are_ignored_and_a_drug_without_a_range_is_nan() -> None:
    first = _response(
        ["a", "b"], np.array([[np.nan, 0.0], [4.0, -1.0], [np.inf, np.nan]]), np.array([[8.0, np.nan]] * 3)
    )
    second = _response(["a"], np.array([[1.0]]), np.array([[16.0]]))

    ranges = drug_ranges([first, second])

    assert ranges.loc["a"].tolist() == [4.0, 8.0]
    assert ranges.loc["b"].isna().all()


def test_ranges_that_do_not_overlap_are_kept_as_they_are() -> None:
    first = _response(["a"], np.array([[1.0]]), np.array([[2.0]]))
    second = _response(["a"], np.array([[5.0]]), np.array([[9.0]]))

    ranges = drug_ranges([first, second])

    assert ranges.loc["a"].tolist() == [5.0, 2.0]


_PARAMS = {"pEC50": 6.0, "slope": 1.0, "front": 1.0, "back": 0.1}
_ERRORS = {"pec50_error": 0.2, "slope_error": 0.1, "front_error": 0.05, "back_error": 0.05}


def _curves(low: np.ndarray, high: np.ndarray, *, seed: int = 0) -> ad.AnnData:
    """A response of fitted curves over the tested ranges *low*..*high*, with errors and covariances."""
    rng = np.random.default_rng(seed)
    shape = low.shape
    adata = ad.AnnData(
        X=(_PARAMS["pEC50"] + rng.normal(0, 0.5, shape)).astype(np.float32),
        var=pd.DataFrame(index=pd.Index([f"d{index}" for index in range(shape[1])])),
        uns={"x_column": "pEC50"},
    )
    for name, value in {**_PARAMS, **_ERRORS}.items():
        if name != "pEC50":
            adata.layers[name] = np.full(shape, value, dtype=np.float32)
    for (first, second), name in COVARIANCES.items():
        adata.layers[name] = np.full(shape, 0.1 * _ERRORS[f"{first}_error"] * _ERRORS[f"{second}_error"], np.float32)
    adata.layers["min_concentration"] = low.astype(np.float32)
    adata.layers["max_concentration"] = high.astype(np.float32)
    return adata


def _params(adata: ad.AnnData, column: int) -> _logistic.CurveParams:
    pec50 = np.asarray(adata.X)[:, column].astype(float)
    return _logistic.CurveParams(pec50, *(adata.layers[name][:, column].astype(float) for name in PARAMETERS[1:]))


def _cov(adata: ad.AnnData, column: int) -> np.ndarray:
    errors = _logistic.CurveParams(*(adata.layers[name][:, column].astype(float) for name in ERRORS))
    return _logistic.covariance(
        errors, {pair: adata.layers[name][:, column].astype(float) for pair, name in COVARIANCES.items()}
    )


def _ranged() -> ad.AnnData:
    """Drug d0 tested over three ranges, d1 over one, d2 without a finite range."""
    low = np.array([[0.01, 0.1, np.nan], [0.1, 0.1, np.nan], [1.0, 0.1, np.nan]])
    high = np.array([[10.0, 100.0, np.nan], [30.0, 100.0, np.nan], [100.0, 100.0, np.nan]])
    return _curves(low, high)


def test_harmonized_auc_integrates_every_curve_of_a_drug_over_its_median_range() -> None:
    adata = _ranged()

    add_harmonized_auc(adata)

    np.testing.assert_allclose(adata.var[HARMONIZED_LOW].iloc[:2], [0.1, 0.1])
    np.testing.assert_allclose(adata.var[HARMONIZED_HIGH].iloc[:2], [30.0, 100.0])
    for column, (low, high) in enumerate([(0.1, 30.0), (0.1, 100.0)]):
        params, bounds = _params(adata, column), (np.full(3, low), np.full(3, high))
        area = adata.layers[HARMONIZED_LAYER][:, column]
        np.testing.assert_allclose(area, _logistic.auc(params, *bounds), rtol=1e-6)
        expected = _logistic.auc_error(params, _cov(adata, column), *bounds)
        np.testing.assert_allclose(adata.layers[HARMONIZED_ERROR_LAYER][:, column], expected, rtol=1e-5)
    assert adata.layers[HARMONIZED_LAYER].dtype == np.float32
    assert np.isnan(adata.layers[HARMONIZED_LAYER][:, 2]).all()
    assert np.isnan(adata.var[HARMONIZED_LOW].iloc[2])


def test_harmonized_auc_equals_the_own_range_auc_for_a_drug_tested_over_one_range() -> None:
    adata = _ranged()

    add_harmonized_auc(adata)

    own = _logistic.auc(_params(adata, 1), np.full(3, 0.1), np.full(3, 100.0))
    np.testing.assert_allclose(adata.layers[HARMONIZED_LAYER][:, 1], own, rtol=1e-6)


def test_harmonized_auc_reads_pec50_from_a_layer_and_is_nan_where_a_parameter_is_nan() -> None:
    plain = _ranged()
    adata = _ranged()
    adata.layers["pEC50"] = np.asarray(adata.X).copy()
    adata.X = np.zeros(adata.shape, dtype=np.float32)
    adata.uns["x_column"] = "LN_IC50"
    adata.layers["slope"][0, 0] = np.nan

    add_harmonized_auc(plain)
    add_harmonized_auc(adata)

    assert np.isnan(adata.layers[HARMONIZED_LAYER][0, 0])
    np.testing.assert_array_equal(adata.layers[HARMONIZED_LAYER][1:], plain.layers[HARMONIZED_LAYER][1:])


def test_a_missing_parameter_layer_raises_and_names_it() -> None:
    adata = _ranged()
    del adata.layers["slope"]
    del adata.layers["max_concentration"]

    with pytest.raises(InvalidInputError, match="slope, max_concentration"):
        add_harmonized_auc(adata)


def test_missing_covariances_warn_and_remove_an_earlier_error_layer(caplog: pytest.LogCaptureFixture) -> None:
    adata = _ranged()
    add_harmonized_auc(adata)
    del adata.layers["cov_front_back"]

    with caplog.at_level(logging.WARNING):
        add_harmonized_auc(adata)

    assert HARMONIZED_LAYER in adata.layers
    assert HARMONIZED_ERROR_LAYER not in adata.layers
    assert [record.getMessage() for record in caplog.records if HARMONIZED_ERROR_LAYER in record.getMessage()] == [
        "AUC_harmonized_error was not computed, the parameter errors are missing: cov_front_back"
    ]


def test_running_it_again_gives_the_same_result() -> None:
    adata = _ranged()
    add_harmonized_auc(adata)
    first = {name: adata.layers[name].copy() for name in (HARMONIZED_LAYER, HARMONIZED_ERROR_LAYER)}
    var = adata.var.copy()

    add_harmonized_auc(adata)

    for name, values in first.items():
        np.testing.assert_array_equal(adata.layers[name], values)
    pd.testing.assert_frame_equal(adata.var, var)


def _table(adata: ad.AnnData) -> pd.DataFrame:
    """One row per curve of *adata*, as ``replicate_fits`` stores it, plus a row of an unknown drug."""
    rows = []
    for row in range(adata.n_obs):
        for column, drug in enumerate(adata.var_names):
            values = {"sample_id": f"s{row}", "pubchem_id": drug, "auc_error": 0.0}
            values["pEC50"] = float(np.asarray(adata.X)[row, column])
            values.update({name: float(adata.layers[name][row, column]) for name in (*PARAMETERS[1:], *ERRORS)})
            values.update({name: float(adata.layers[name][row, column]) for name in COVARIANCES.values()})
            values["status"] = "fitted"
            rows.append(values)
    rows.append({**rows[0], "pubchem_id": "unknown"})
    table = pd.DataFrame(rows)
    table["pubchem_id"] = table["pubchem_id"].astype("category")
    return table


def test_replicate_fits_rows_get_the_auc_over_their_drugs_bounds_after_auc_error() -> None:
    adata = _ranged()
    adata.uns[REPLICATE_FITS_KEY] = _table(adata)

    add_harmonized_auc(adata)

    table = adata.uns[REPLICATE_FITS_KEY]
    columns = list(table.columns)
    assert columns[columns.index("auc_error") + 1 : columns.index("auc_error") + 3] == [
        HARMONIZED_LAYER,
        HARMONIZED_ERROR_LAYER,
    ]
    expected = adata.layers[HARMONIZED_LAYER].ravel()
    np.testing.assert_allclose(table[HARMONIZED_LAYER].iloc[:-1], expected, rtol=1e-6, equal_nan=True)
    expected_error = adata.layers[HARMONIZED_ERROR_LAYER].ravel()
    np.testing.assert_allclose(table[HARMONIZED_ERROR_LAYER].iloc[:-1], expected_error, rtol=1e-6, equal_nan=True)
    assert np.isnan(table[HARMONIZED_LAYER].iloc[-1])

    add_harmonized_auc(adata)

    assert list(adata.uns[REPLICATE_FITS_KEY].columns) == columns
