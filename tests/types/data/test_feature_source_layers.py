"""Reading the layers of a sample view, such as the raw counts behind gene expression."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.components.featurizers._dense import view_matrix
from drevalpy.data import synthetic
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import FeatureSource


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    data = synthetic(n_samples=10, n_drugs=3, seed=4)
    expression = data.mdata.mod["gene_expression"]
    expression.layers["counts"] = np.round(np.exp2(np.asarray(expression.X)) * 10).astype(np.float32)
    expression.uns["layer_units"] = {"counts": "rsem_expected_count"}
    return data


def test_a_layer_is_read_like_its_view(dataset: Dataset) -> None:
    source = FeatureSource(dataset, "sample")
    ids = np.array([dataset.sample_ids[3], "unknown", dataset.sample_ids[0]])

    counts = source.view("gene_expression", ids, layer="counts")
    layers = dataset.mdata.mod["gene_expression"].layers
    assert layers is not None
    stored = np.asarray(layers["counts"])
    row = {sample: i for i, sample in enumerate(dataset.mdata.mod["gene_expression"].obs_names)}

    assert source.layers("gene_expression") == ("counts",)
    np.testing.assert_array_equal(counts[0], stored[row[ids[0]]])
    assert np.isnan(counts[1]).all()
    assert counts.shape[1] == len(source.feature_names("gene_expression"))
    assert source.expression_unit("gene_expression", layer="counts") == "rsem_expected_count"


def test_view_matrix_aligns_a_layer_by_the_view_columns(dataset: Dataset) -> None:
    source = FeatureSource(dataset, "sample")
    names = source.feature_names("gene_expression")
    assert names is not None
    picked = (names[4], names[1])

    matrix = view_matrix(source, "gene_expression", dataset.sample_ids, picked, layer="counts")

    full = source.view("gene_expression", dataset.sample_ids, layer="counts")
    np.testing.assert_array_equal(matrix, full[:, [4, 1]])


def test_an_unknown_layer_and_a_drug_view_have_none(dataset: Dataset) -> None:
    source = FeatureSource(dataset, "sample")

    with pytest.raises(KeyError, match="has no layer 'raw'. Available: \\['counts'\\]"):
        source.view("gene_expression", dataset.sample_ids, layer="raw")
    assert FeatureSource(dataset, "drug").layers("gene_expression") == ()
    assert source.layers("missing") == ()
