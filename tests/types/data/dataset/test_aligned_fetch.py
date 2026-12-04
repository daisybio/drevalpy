"""Aligned fetch: the one implementation of rows aligned to a list of IDs."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from drevalpy.types.data.dataset._aligned_fetch import aligned_fetch

DATA = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def _fetch(ids: list[str]) -> np.ndarray:
    return aligned_fetch(pd.Index(["a", "b", "c"]), np.array(ids), DATA, entity_label="sample")


def test_rows_follow_the_requested_order_as_float32_and_an_empty_request_keeps_the_width() -> None:
    result = _fetch(["c", "a", "c"])

    np.testing.assert_array_equal(result, np.array([[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]], dtype=np.float32))
    assert result.dtype == np.float32
    assert _fetch([]).shape == (0, DATA.shape[1])


def test_missing_ids_become_nan_rows_and_are_logged_once_with_at_most_five_named(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="drevalpy.types.data.dataset._aligned_fetch"):
        complete = _fetch(["a", "b"])
        assert caplog.text == ""
        result = _fetch(["a", *(f"absent{i}" for i in range(7))])

    assert not np.isnan(complete).any()
    assert not np.isnan(result[0]).any()
    assert np.isnan(result[1:]).all()
    assert "7 of 8 sample IDs not found" in caplog.text
    assert caplog.text.count("absent") == 5
