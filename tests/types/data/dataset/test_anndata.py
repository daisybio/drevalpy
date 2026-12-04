"""Reading an AnnData: densified matrices and real layer names."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from drevalpy.types.data.dataset._anndata import layer_names, to_dense


def test_a_sparse_matrix_is_densified_with_its_implicit_zeros() -> None:
    dense = np.array([[1.0, 0.0], [0.0, 2.0]])

    result = to_dense(sparse.csr_matrix(dense))

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, dense)


def test_objects_without_toarray_are_returned_unchanged() -> None:
    array, frame = np.array([[1.0, 2.0]]), pd.DataFrame({"a": [1.0]})

    assert to_dense(array) is array
    assert to_dense(frame) is frame
    assert to_dense(None) is None


def test_layer_names_are_only_the_named_layers_in_insertion_order() -> None:
    adata = ad.AnnData(X=np.zeros((1, 1), dtype=np.float32))
    adata.layers["b"] = adata.X
    adata.layers["a"] = adata.X

    assert layer_names(adata) == ["b", "a"]
