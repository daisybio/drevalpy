"""The response pairs handed to predictors."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.data import synthetic
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.data.selection_mask import SelectionMask


@pytest.fixture()
def pairs() -> ResponseTable:
    """Two measured pairs across two samples and two drugs."""
    return ResponseTable(
        response=np.array([1.0, 2.0]),
        sample_ids=np.array(["cl1", "cl2"]),
        drug_ids=np.array(["d1", "d2"]),
    )


class TestValidation:
    @pytest.mark.parametrize(
        ("sample_ids", "message"),
        [(["cl1", "cl2", "cl3"], "sample_ids must be one-dimensional"), ("cl1", "sample_ids must be one-dimensional")],
        ids=["one-value-per-pair", "one-dimensional"],
    )
    def test_identifiers_need_one_value_per_pair(self, sample_ids: object, message: str):
        with pytest.raises(ValueError, match=message):
            ResponseTable(np.ones(2), np.array(sample_ids), np.array(["d1", "d2"]))


class TestLength:
    def test_nan_responses_still_count_as_pairs(self):
        """NaN marks an unmeasured pair; filtering happens in the predictors, not here."""
        with_nan = ResponseTable(
            response=np.array([1.0, np.nan]),
            sample_ids=np.array(["cl1", "cl2"]),
            drug_ids=np.array(["d1", "d2"]),
        )

        assert len(with_nan) == 2


class TestSubset:
    def test_a_boolean_mask_keeps_the_selected_pairs_in_order(self, pairs: ResponseTable):
        subset = pairs[np.array([False, True])]

        assert subset.response.tolist() == [2.0]
        assert subset.sample_ids.tolist() == ["cl2"]
        assert subset.drug_ids.tolist() == ["d2"]

    def test_slicing_selects_entries_in_order(self, pairs: ResponseTable):
        assert pairs[:1].sample_ids.tolist() == ["cl1"]


class TestLayers:
    def test_a_layer_needs_one_value_per_pair(self):
        with pytest.raises(ValueError, match="regulation"):
            ResponseTable(
                np.array([1.0, 2.0]), np.array(["s1", "s2"]), np.array(["d1", "d2"]), {"regulation": np.zeros(3)}
            )

    def test_subset_keeps_the_layers_aligned(self):
        pairs = ResponseTable(
            np.array([1.0, 2.0, 3.0]),
            np.array(["s1", "s2", "s3"]),
            np.array(["d1", "d1", "d1"]),
            {"regulation": np.array([-1.0, 0.0, 1.0])},
        )

        assert pairs[np.array([True, False, True])].layers["regulation"].tolist() == [-1.0, 1.0]

    def test_from_dataset_reads_a_layer_at_the_observed_pairs_of_a_shuffled_scope(self):
        dataset = synthetic(n_samples=6, n_drugs=3, seed=1)
        scope = SelectionMask(np.ones(dataset.response_matrix.shape, dtype=bool), pair_seed=3)

        pairs = ResponseTable.from_dataset(dataset, scope, observed_only=True, layers=("regulation",))

        positions = scope.pairs[~np.isnan(dataset.response_matrix[scope.pairs[:, 0], scope.pairs[:, 1]])]
        expected = dataset.get_response_layer("regulation")[positions[:, 0], positions[:, 1]]
        np.testing.assert_array_equal(pairs.layers["regulation"], expected)
        assert len(pairs.layers["regulation"]) == len(pairs)

    def test_from_dataset_leaves_out_a_layer_the_dataset_lacks(self):
        dataset = synthetic(n_samples=4, n_drugs=2, seed=1)
        scope = SelectionMask(np.ones(dataset.response_matrix.shape, dtype=bool))

        pairs = ResponseTable.from_dataset(dataset, scope, layers=("no_such_layer",))

        assert dict(pairs.layers) == {}
