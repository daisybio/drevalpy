"""Tests for the per-drug range rule of the shared AUC in :mod:`drevalpy.data._concat_auc`."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from drevalpy.data._concat_auc import shared_ranges


def _response(drugs: list[str], low: np.ndarray, high: np.ndarray) -> ad.AnnData:
    adata = ad.AnnData(X=np.zeros(low.shape, dtype=np.float32), var=pd.DataFrame(index=pd.Index(drugs)))
    adata.layers["min_concentration"] = low.astype(np.float32)
    adata.layers["max_concentration"] = high.astype(np.float32)
    return adata


def test_low_is_the_largest_median_minimum_and_high_the_smallest_median_maximum() -> None:
    first = _response(["a", "b"], np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 5.0]]), np.full((3, 2), 50.0))
    second = _response(["b", "a"], np.array([[2.0, 0.5], [2.0, 0.5]]), np.array([[10.0, 90.0], [10.0, 70.0]]))

    ranges = shared_ranges([first, second])

    assert list(ranges.index) == ["a", "b"]
    # a: minima medians 3 and 0.5, maxima medians 50 and 80
    assert ranges.loc["a", "auc_shared_low"] == 3.0
    assert ranges.loc["a", "auc_shared_high"] == 50.0
    # b: minima medians 5 and 2, maxima medians 50 and 10
    assert ranges.loc["b", "auc_shared_low"] == 5.0
    assert ranges.loc["b", "auc_shared_high"] == 10.0


def test_a_drug_of_one_input_gets_its_medians_and_the_index_is_the_union_in_first_seen_order() -> None:
    first = _response(["a"], np.array([[1.0], [3.0]]), np.array([[10.0], [30.0]]))
    second = _response(["c", "a"], np.array([[7.0, 2.0]]), np.array([[70.0, 20.0]]))

    ranges = shared_ranges([first, second])

    assert list(ranges.index) == ["a", "c"]
    assert ranges.loc["c"].tolist() == [7.0, 70.0]
    assert ranges.loc["a"].tolist() == [2.0, 20.0]


def test_non_finite_and_non_positive_values_are_ignored_and_a_drug_without_a_range_is_nan() -> None:
    first = _response(
        ["a", "b"], np.array([[np.nan, 0.0], [4.0, -1.0], [np.inf, np.nan]]), np.array([[8.0, np.nan]] * 3)
    )
    second = _response(["a"], np.array([[1.0]]), np.array([[16.0]]))

    ranges = shared_ranges([first, second])

    assert ranges.loc["a"].tolist() == [4.0, 8.0]
    assert ranges.loc["b"].isna().all()


def test_ranges_that_do_not_overlap_are_kept_as_they_are() -> None:
    first = _response(["a"], np.array([[1.0]]), np.array([[2.0]]))
    second = _response(["a"], np.array([[5.0]]), np.array([[9.0]]))

    ranges = shared_ranges([first, second])

    assert ranges.loc["a"].tolist() == [5.0, 2.0]
