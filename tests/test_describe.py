"""Tests for :func:`drevalpy.describe`."""

from __future__ import annotations

import drevalpy
from drevalpy._describe import COLUMNS
from drevalpy.models import ModelSpec


def test_one_row_per_model_with_the_columns_of_the_tsv() -> None:
    table = drevalpy.describe(["ElasticNet", ModelSpec.from_name("NaiveDrugMeanPredictor")])

    assert table["model"].tolist() == ["ElasticNet", "NaiveDrugMeanPredictor"]
    assert list(table.columns) == list(COLUMNS)
    assert table["early_stopping"].iloc[0] == "none"
    assert table["sample_featurizer"].iloc[0] == "scaledGeneExpression"
