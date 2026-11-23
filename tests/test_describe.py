"""Tests for :func:`drevalpy.describe`."""

from __future__ import annotations

import drevalpy
from drevalpy._describe import COLUMNS
from drevalpy.models import ModelSpec


def test_one_row_per_model_with_the_columns_of_the_tsv() -> None:
    rows = drevalpy.describe(["ElasticNet", ModelSpec.from_name("NaiveDrugMeanPredictor")])

    assert [row["model"] for row in rows] == ["ElasticNet", "NaiveDrugMeanPredictor"]
    assert all(list(row) == list(COLUMNS) for row in rows)
    assert rows[0]["early_stopping"] == "none"
    assert rows[0]["sample_featurizer"] != ""


def test_no_models_give_no_rows() -> None:
    assert drevalpy.describe([]) == []
